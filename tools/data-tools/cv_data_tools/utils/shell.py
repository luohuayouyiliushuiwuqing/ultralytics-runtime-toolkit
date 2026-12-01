# coding: utf-8
"""
shell.py
异步 shell 工具执行模块
支持实时输出、日志集成、错误捕获。
"""

import asyncio
import os
from pathlib import Path

from cv_data_tools.config.config import PROJECT_ROOT
from .logger import get_logger


logger = get_logger()
SCRIPTS_DIR = Path(PROJECT_ROOT) / "scripts"


async def run_shell_async(
    script_name: str,
    *args,
    env: dict | None = None,
    output_file: str | Path | None = None,
) -> int:
    """
    异步执行 shell 脚本（实时输出）
    ---
    参数:
        script_name (str): 脚本名称，如 'upload_with_path.sh'
        *args: 脚本参数
        env (dict): 附加环境变量
        output_file (Path/str): 可选，将输出保存到文件
    返回:
        int: 脚本退出码 (0 表示成功)
    """

    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        logger.error(f"❌ Shell script not found: {script_path}")
        raise FileNotFoundError(script_path)

    # 命令组装
    cmd = ["bash", str(script_path)] + list(args)
    logger.info(f"🚀 [ASYNC] Running shell: {' '.join(cmd)}")

    # 环境变量
    env_vars = os.environ.copy()
    if env:
        env_vars.update(env)

    # 输出文件（可选）
    file_handle = None
    if output_file:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        file_handle = open(output_file, "w", encoding="utf-8")
        logger.info(f"📄 Logging output to {output_file}")

    # 启动进程
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env_vars,
    )

    # 实时读取 stdout / stderr
    async def _read_stream(stream, label, color):
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode().rstrip()
            logger.info(f"{label} {text}")
            if file_handle:
                file_handle.write(f"{label} {text}\n")
                file_handle.flush()

    await asyncio.gather(
        _read_stream(process.stdout, "📤", "green"),
        _read_stream(process.stderr, "⚠️", "red"),
    )

    returncode = await process.wait()

    if file_handle:
        file_handle.close()

    if returncode == 0:
        logger.info(f"✅ Shell script finished successfully → {script_name}")
    else:
        logger.error(f"💥 Shell script failed ({returncode}) → {script_name}")
        raise RuntimeError(f"Shell script failed with code {returncode}")

    return returncode
