import os
from pathlib import Path

from huggingface_hub import snapshot_download

from cv_data_tools.utils.logger import get_logger


logger = get_logger()


def download_segformer_model(output_dir="./models/segformer-b0", repo_id="nvidia/segformer-b0-finetuned-ade-512-512"):
    """Download the SegFormer model used by background foreground masking."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    target_dir = Path(output_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading model from {repo_id} to {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=4,
    )
    logger.info("Model download completed")
    return target_dir