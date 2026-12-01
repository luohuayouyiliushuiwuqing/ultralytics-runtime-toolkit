import os
import tarfile
import zstandard as zstd
from tqdm import tqdm
from cv_data_tools.utils.logger import get_logger

logger = get_logger()


def get_total_size(path: str) -> int:
    """计算文件或目录的总大小"""
    try:
        if os.path.isfile(path):
            return os.path.getsize(path)
        total = 0
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    continue
        return total
    except OSError as e:
        logger.error(f"Error calculating size: {e}")
        return 0


def compress_to_tar_zst(source_path: str, output_path: str, compression_level: int = 15, threads: int = 0) -> None:
    """
    将文件/目录压缩为 tar.zst 格式

    Args:
        source_path: 待压缩的文件/目录路径
        output_path: 输出的 .tar.zst 路径
        compression_level: 压缩级别（1-22）
        threads: 线程数（0 表示自动使用所有核心）
        chunk_size: 每次处理的块大小

    Raises:
        ValueError: 当参数无效时
        OSError: 当文件操作失败时
    """
    source_path = os.path.abspath(source_path)
    output_path = os.path.abspath(output_path)

    # 参数验证
    if not os.path.exists(source_path):
        raise ValueError(f"Source path does not exist: {source_path}")

    if not 1 <= compression_level <= 22:
        raise ValueError(f"Compression level must be between 1 and 22, got {compression_level}")

    if threads < 0:
        raise ValueError(f"Threads must be non-negative, got {threads}")

    # 检查输出目录是否可写
    output_dir = os.path.dirname(output_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    if not os.access(output_dir, os.W_OK):
        raise OSError(f"Output directory is not writable: {output_dir}")

    total_size = get_total_size(source_path)
    logger.info(f"开始压缩：{source_path}（总大小：{total_size/1024/1024:.2f} MB）")

    try:
        # 初始化 zstd 压缩器
        cctx = zstd.ZstdCompressor(level=compression_level, threads=threads)

        with (
            open(output_path, "wb") as f_out,
            cctx.stream_writer(f_out) as compressor,
            tarfile.open(fileobj=compressor, mode="w|") as tar,
            tqdm(total=total_size, unit="B", unit_scale=True, desc="压缩进度") as pbar,
        ):

            def update_progress():
                """更新进度条"""
                try:
                    progress = compressor.tell()
                    if progress > pbar.n:
                        pbar.update(progress - pbar.n)
                except Exception:
                    pass

            if os.path.isfile(source_path):
                tar.add(source_path, arcname=os.path.basename(source_path))
                update_progress()
            else:
                for root, _, files in os.walk(source_path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, start=os.path.dirname(source_path))
                        try:
                            tar.add(file_path, arcname=arcname)
                            update_progress()
                        except OSError as e:
                            logger.warning(f"跳过文件 {file_path}: {e}")
                            continue

    except Exception as e:
        # 清理可能产生的不完整输出文件
        if os.path.exists(output_path):
            os.remove(output_path)
        raise OSError(f"压缩失败: {e}") from e

    logger.info(f"压缩完成：{output_path}（大小：{os.path.getsize(output_path)/1024/1024:.2f} MB）")


# 示例：压缩 COCO 数据集目录为 tar.zst
if __name__ == "__main__":
    compress_to_tar_zst(
        source_path="/data/dataset",  # 待压缩的源目录
        output_path="/data/COCO_compressed.tar.zst",  # 输出路径
        compression_level=18,  # 较高压缩级别（适合存储，牺牲部分速度）
        threads=0,  # 自动使用所有 CPU 核心
    )
