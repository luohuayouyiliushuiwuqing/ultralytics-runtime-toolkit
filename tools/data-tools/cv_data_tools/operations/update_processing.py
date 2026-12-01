import os
import time
import socket
import glob
import paramiko
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


def upload_single_file(file_path, remote_user, remote_host, remote_port, remote_dir, timeout, progress, password=None, key_filename=None):
    """
    单个文件上传（带断点续传、自动重试）
    """
    file_name = os.path.basename(file_path)
    remote_path = os.path.join(remote_dir, file_name)
    local_size = os.path.getsize(file_path)  # 本地文件总大小
    ssh = None
    sftp = None

    while True:
        try:
            # 建立SSH连接
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # 自动接受未知主机密钥
            ssh.connect(
                hostname=remote_host,
                port=remote_port,
                username=remote_user,
                password=password,
                key_filename=key_filename,
                timeout=timeout,  # 连接超时
            )

            # 建立SFTP会话
            sftp = ssh.open_sftp()
            sftp.get_channel().settimeout(timeout)  # 传输超时设置

            # 检查远程文件状态（实现断点续传）
            try:
                remote_stat = sftp.stat(remote_path)
                remote_size = remote_stat.st_size  # 远程文件当前大小

                if remote_size == local_size:
                    # 远程文件已完整，无需传输
                    print(f"ℹ️ {file_name} 已完整上传，跳过")
                    progress.update(1)
                    return f"✅ {file_name} 已存在"
                elif remote_size > local_size:
                    # 远程文件大于本地，删除后重新上传
                    print(f"⚠️ {file_name} 远程文件异常（大于本地），删除后重新上传")
                    sftp.remove(remote_path)
                    remote_size = 0
                else:
                    # 从断点续传
                    print(f"⚠️ {file_name} 继续传输（已传 {remote_size}/{local_size} 字节）")

            except FileNotFoundError:
                # 远程文件不存在，从头开始
                remote_size = 0
                print(f"ℹ️ {file_name} 开始上传")

            # 执行传输（带进度条）
            with open(file_path, "rb") as local_file:
                local_file.seek(remote_size)  # 定位到断点位置
                with sftp.file(remote_path, "ab") as remote_file:  # 追加模式写入
                    # 单个文件的传输进度条
                    with tqdm(
                        total=local_size,
                        initial=remote_size,
                        desc=f"传输 {file_name}",
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        leave=False,  # 完成后不保留进度条
                    ) as pbar:
                        while True:
                            # 每次读取4MB数据块（平衡效率和进度更新频率）
                            data = local_file.read(4 * 1024 * 1024)
                            if not data:
                                break  # 传输完成
                            remote_file.write(data)
                            pbar.update(len(data))  # 更新单个文件进度

            # 验证传输完整性
            final_remote_size = sftp.stat(remote_path).st_size
            if final_remote_size == local_size:
                progress.update(1)  # 更新总进度
                return f"✅ {file_name} 上传完成"
            else:
                raise Exception(f"传输校验失败（本地 {local_size} vs 远程 {final_remote_size}）")

        except (paramiko.SSHException, socket.timeout, IOError, Exception) as e:
            # 捕获所有可能的异常（网络中断、超时等），重试
            print(f"⚠️ {file_name} 传输失败：{str(e)}，5秒后重试...")
            time.sleep(5)
        except KeyboardInterrupt:
            # 用户中断
            print(f"\n⛔ {file_name} 被用户中断")
            return f"❌ {file_name} 中断"
        finally:
            # 确保连接关闭
            if sftp:
                try:
                    sftp.close()
                except:
                    pass
            if ssh:
                try:
                    ssh.close()
                except:
                    pass


def upload_files(
    local_dir=".",
    remote_user="",
    remote_host="",
    remote_port=22,
    remote_dir="/data",
    file_pattern="archive_*.tar.zst*",
    timeout=300,
    max_workers=4,
    password=None,
    key_filename=None,
):
    """
    多线程文件上传（基于SFTP，带断点续传、进度条、自动重试）
    """
    if not remote_user or not remote_host:
        raise ValueError("remote_user and remote_host are required")
    # 获取符合条件的文件列表（按名称排序）
    files = sorted(glob.glob(os.path.join(local_dir, file_pattern)))
    if not files:
        print("⚠️ 未找到符合条件的文件")
        return

    # 显示上传信息
    print(f"🚀 准备上传 {len(files)} 个文件到 {remote_user}@{remote_host}:{remote_dir}")
    print(f"📂 本地目录：{local_dir}")
    print(f"🔗 并发数：{max_workers}，超时时间：{timeout}秒")

    # 总进度条
    with tqdm(total=len(files), desc="总进度", unit="个") as progress:
        # 多线程执行
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_file = {
                executor.submit(
                    upload_single_file,
                    file_path=f,
                    remote_user=remote_user,
                    remote_host=remote_host,
                    remote_port=remote_port,
                    remote_dir=remote_dir,
                    timeout=timeout,
                    progress=progress,
                    password=password,
                    key_filename=key_filename,
                ): f
                for f in files
            }

            # 处理结果
            for future in as_completed(future_to_file):
                result = future.result()
                print(result)

    print("🎉 所有文件处理完成！")


if __name__ == "__main__":
    # 示例调用（根据实际情况修改参数）
    upload_files(
        local_dir="/data/compressed",
        remote_user="ubuntu",
        remote_host="example.com",
        remote_port=22,  # SSH默认端口
        remote_dir="/data",
        file_pattern="archive_*.tar.zst*",
        timeout=300,  # 5分钟超时
        max_workers=4,  # 4个并发线程
        # 认证方式二选一：密钥（推荐）或密码
        key_filename="/home/user/.ssh/id_rsa",  # 私钥路径
        # password="your_remote_password",  # 若使用密码认证，取消注释此行
    )
