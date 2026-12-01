"""CLI entry point for the cv-data-tools package."""

import asyncio
import importlib
import os

import click


def _load(module_name, requires):
    """Import a command module and turn missing optional dependencies into a clean CLI error."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise click.ClickException(f"缺少依赖（{requires}），请先安装: pip install {requires}") from exc


@click.group()
def cli():
    """Computer vision dataset and video processing toolkit."""


@cli.command("video2img")
@click.option("--input", "-i", required=True, type=str, help="Input video/video folder path")
@click.option("--output", "-o", required=True, type=str, help="Output image folder")
@click.option("--interval", "-n", default=10, type=int, help="Save every N frames")
def video2img(input, output, interval):
    """Extract frames from a video or a folder of videos."""
    video_processing = _load("cv_data_tools.operations.video_processing", "opencv-python")

    if not os.path.exists(input):
        raise click.ClickException(f"Input path does not exist: {input}")
    if os.path.isfile(input):
        video_processing.extract_frames_from_video(input, output, interval)
    elif os.path.isdir(input):
        video_processing.extract_frames_from_folder(input, output, interval)


@cli.command("dataset_split")
@click.option("--input", "-i", required=True, type=str, help="Input dataset folder path")
@click.option("--output", "-o", required=True, type=str, help="Output dataset folder")
@click.option("--train", "-t", default=0.8, type=float, help="Training set ratio")
@click.option("--val", "-v", default=0.0, type=float, help="Validation set ratio")
@click.option("--test", "-e", default=0.0, type=float, help="Test set ratio")
@click.option("--seed", default=42, type=int, help="Random seed")
def dataset_split(input, output, train, val, test, seed):
    """Split a dataset into training, validation and test sets."""
    dataset_processing = _load("cv_data_tools.operations.dataset_processing", "opencv-python")

    if abs(train + val + test - 1.0) > 1e-6:
        val = 1.0 - train
        test = 0.0
        click.echo(f"Ratios must sum to 1.0; using train={train}, val={val}, test={test}")
    if not os.path.isdir(input):
        raise click.ClickException(f"Input path is not a folder: {input}")
    dataset_processing.partition_dataset(input, output, train, val, test, seed=seed)


@cli.command("separate_empty_labels")
@click.option("--input", "-i", required=True, type=str, help="Input dataset root")
@click.option("--output", "-o", required=True, type=str, help="Output folder for moved images")
@click.option("--remove", "remove_empty", is_flag=True, help="Delete empty-label images instead of moving them")
def separate_empty_labels(input, output, remove_empty):
    """Separate images that have no label file."""
    dataset_processing = _load("cv_data_tools.operations.dataset_processing", "opencv-python")

    dataset_processing.separate_empty_labels(input, output, remove_empty)


@cli.command("count_labels")
@click.option("--input", "-i", required=True, type=str, help="Input label folder path")
def count_labels(input):
    """Count labels in a dataset."""
    dataset_processing = _load("cv_data_tools.operations.dataset_processing", "opencv-python")

    dataset_processing.count_labels(input)


@cli.command("sample_dataset")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--output", "-o", required=True, type=str, help="Output dataset folder")
@click.option("--num-samples", "-n", default=3000, type=int, help="Number of samples to copy")
@click.option("--seed", default=42, type=int, help="Random seed")
@click.option("--skip-empty-labels", is_flag=True, help="Skip images without labels instead of creating empty labels")
def sample_dataset(images, labels, output, num_samples, seed, skip_empty_labels):
    """Sample a smaller paired image-label dataset."""
    sample_processing = _load("cv_data_tools.operations.sample_processing", "opencv-python")

    sample_processing.sample_dataset(
        images,
        labels,
        output,
        num_samples=num_samples,
        seed=seed,
        copy_without_label=not skip_empty_labels,
    )


@cli.command("download_model")
@click.option("--output", "-o", default="./models/segformer-b0", type=str, help="Output model directory")
@click.option(
    "--repo-id",
    default="nvidia/segformer-b0-finetuned-ade-512-512",
    type=str,
    help="Hugging Face repo id",
)
def download_model(output, repo_id):
    """Download the SegFormer model used by background masking."""
    model_processing = _load("cv_data_tools.operations.model_processing", "huggingface-hub")

    model_processing.download_segformer_model(output_dir=output, repo_id=repo_id)


@cli.command("get_fg")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--sam-model-path", required=True, type=str, help="Local SAM model path")
@click.option("--output", "-o", default="./uav_fg", type=str, help="Output foreground folder")
@click.option("--num-samples", "-n", default=float("inf"), type=float, help="Number of foregrounds to generate")
@click.option("--min-box-size", default=150, type=int, help="Minimum bounding box size to keep")
def get_fg(images, labels, sam_model_path, output, num_samples, min_box_size):
    """Generate foreground RGBA cutouts from images and YOLO labels."""
    foreground_generation = _load("cv_data_tools.operations.foreground_generation", "torch ultralytics")

    worker = foreground_generation.FGCreator(
        image_dir_path=images,
        label_dir_path=labels,
        sam_model_path=sam_model_path,
        output_dir=output,
        nums=num_samples,
        min_box_size=min_box_size,
    )
    worker.batch()


@cli.command("pipeline")
@click.option("--foregrounds", "-f", required=True, type=str, help="Foreground folder path")
@click.option("--backgrounds", "-b", required=True, type=str, help="Background folder path")
@click.option("--output-images", "-i", required=True, type=str, help="Output image folder")
@click.option("--output-labels", "-l", required=True, type=str, help="Output label folder")
@click.option("--class-id", default=0, type=int, help="YOLO class id")
@click.option("--num-samples", "-n", default=10, type=int, help="Number of augmented samples to generate")
@click.option("--model-path", default="./models/segformer-b0", type=str, help="Local SegFormer model path")
def pipeline(foregrounds, backgrounds, output_images, output_labels, class_id, num_samples, model_path):
    """Blend foregrounds and backgrounds to generate augmented samples."""
    pipeline_processing = _load(
        "cv_data_tools.operations.pipeline_processing", "torch transformers Pillow"
    )

    try:
        augmentor = pipeline_processing.DroneDataAugmentor(
            fg_dir=foregrounds,
            bg_dir=backgrounds,
            out_img_dir=output_images,
            out_label_dir=output_labels,
            class_id=class_id,
            model_path=model_path,
        )
    except ImportError as exc:
        raise click.ClickException("缺少依赖（torch transformers Pillow），请先安装") from exc
    augmentor.process_batch(num_samples)


@cli.command("draw_boxes")
@click.option("--images", "-i", required=True, type=str, help="Input image folder path")
@click.option("--labels", "-l", required=True, type=str, help="Input label folder path")
@click.option("--output", "-o", required=True, type=str, help="Output folder for annotated images")
def draw_boxes_command(images, labels, output):
    """Draw YOLO bounding boxes on images."""
    box_processing = _load("cv_data_tools.operations.box_processing", "opencv-python")

    box_processing.draw_boxes(images, labels, output)


@cli.command("filter_foregrounds")
@click.option("--input", "-i", required=True, type=str, help="Input foreground folder path")
@click.option("--output", "-o", required=True, type=str, help="Output folder for kept foregrounds")
def filter_foregrounds(input, output):
    """Remove foreground images with disconnected components."""
    foreground_processing = _load(
        "cv_data_tools.operations.foreground_processing", "opencv-python numpy"
    )

    foreground_processing.filter_disconnected_foregrounds(input, output)


@cli.command("background_mask")
@click.option("--input", "-i", required=True, type=str, help="Input background image path")
@click.option("--output", "-o", required=True, type=str, help="Output mask path")
@click.option("--model-path", default="./models/segformer-b0", type=str, help="Local SegFormer model path")
def background_mask(input, output, model_path):
    """Generate an occlusion mask for a background image."""
    foreground_processing = _load(
        "cv_data_tools.operations.foreground_processing", "torch transformers Pillow"
    )

    try:
        extractor = foreground_processing.BackgroundForegroundExtractor(model_path=model_path)
    except ImportError as exc:
        raise click.ClickException("缺少依赖（torch transformers Pillow），请先安装") from exc
    mask = extractor.extract_occlusion_mask(input)

    import cv2

    if not cv2.imwrite(output, mask):
        raise click.ClickException(f"Failed to write mask to {output}")


@cli.command("compress")
@click.option("--input", "-i", required=True, type=str, help="File or directory to compress")
@click.option("--output", "-o", required=True, type=str, help="Output .tar.zst path")
@click.option("--level", default=15, type=int, help="zstd compression level (1-22)")
@click.option("--threads", default=0, type=int, help="Compression threads (0 = auto)")
def compress(input, output, level, threads):
    """Compress a file or directory to tar.zst."""
    from pathlib import Path

    compress_processing = _load("cv_data_tools.operations.compress_processing", "zstandard tqdm")

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    compress_processing.compress_to_tar_zst(input, output, compression_level=level, threads=threads)


@cli.command("upload")
@click.option("--local-dir", "-i", required=True, type=str, help="Local directory containing archives")
@click.option("--remote", "-r", required=True, type=str, help="Remote target as user@host")
@click.option("--remote-dir", "-d", default="/data", type=str, help="Remote directory")
@click.option("--port", default=22, type=int, help="SSH port")
@click.option("--pattern", default="archive_*.tar.zst*", type=str, help="File glob pattern")
@click.option("--timeout", default=300, type=int, help="Per-file timeout in seconds")
@click.option("--workers", default=4, type=int, help="Concurrent uploads")
@click.option("--password", default=None, type=str, help="SSH password (or use --key-file)")
@click.option("--key-file", default=None, type=str, help="SSH private key path")
def upload(local_dir, remote, remote_dir, port, pattern, timeout, workers, password, key_file):
    """Upload files over SFTP with resume and retry."""
    update_processing = _load("cv_data_tools.operations.update_processing", "paramiko tqdm")

    if "@" not in remote:
        raise click.BadParameter("--remote must be user@host")
    remote_user, remote_host = remote.rsplit("@", 1)
    update_processing.upload_files(
        local_dir=local_dir,
        remote_user=remote_user,
        remote_host=remote_host,
        remote_port=port,
        remote_dir=remote_dir,
        file_pattern=pattern,
        timeout=timeout,
        max_workers=workers,
        password=password,
        key_filename=key_file,
    )


@cli.command("run-script")
@click.option("--script", "-s", required=True, type=str, help="Script name")
@click.option("--args", "-a", required=True, type=str, help="Arguments")
def run_script(script, args):
    """Run a shell script from cv_data_tools/scripts."""
    import shlex

    shell = _load("cv_data_tools.utils.shell", "click")

    asyncio.run(shell.run_shell_async(script, *shlex.split(args)))


if __name__ == "__main__":
    cli()
