"""Full pipeline: download -> extract -> upload to CVAT."""

import os

from dataset_builder.config import config
from dataset_builder.cvat_client import CVATClient, collect_images
from dataset_builder.downloader import download_batch
from dataset_builder.frame_extractor import extract_frames, PerceptualHasher


def cmd_pipeline(args):
    """Handle the 'pipeline' CLI command."""
    output_dir = args.output_dir
    video_dir = os.path.join(output_dir, "videos")
    frames_dir = os.path.join(output_dir, "frames")

    # Resolve filter API key: CLI flag > env var > None
    filter_api_key = (
        getattr(args, "filter_api_key", None)
        or config.gemini_api_key
        or None
    )
    if getattr(args, "no_filter", False):
        filter_api_key = None

    # Step 1: Download
    print("=" * 60)
    print("STEP 1: Downloading videos")
    print("=" * 60)
    downloaded = download_batch(
        sources=[args.query],
        output_dir=video_dir,
        max_per_query=args.max_videos,
        quality=args.quality,
        filter_api_key=filter_api_key,
        filter_model=getattr(args, "filter_model", config.gemini_model),
    )

    if not downloaded:
        print("No videos downloaded. Aborting.")
        return

    # Step 2: Extract frames
    print("\n" + "=" * 60)
    print("STEP 2: Extracting representative frames")
    print("=" * 60)
    hasher = PerceptualHasher()
    total_frames = 0

    for video_path in downloaded:
        accepted = extract_frames(
            video_path,
            output_dir=frames_dir,
            sample_interval=args.sample_interval,
            max_frames=args.max_frames,
            hasher=hasher,
        )
        total_frames += len(accepted)

    if total_frames == 0:
        print("No frames extracted. Aborting.")
        return

    # Step 3: Upload to CVAT
    print("\n" + "=" * 60)
    print("STEP 3: Uploading to CVAT")
    print("=" * 60)
    images = collect_images(frames_dir)

    project_id = args.project_id or config.cvat_project_id or None
    client = CVATClient()

    task_id = client.create_task(
        name=args.task_name,
        project_id=project_id,
    )

    client.upload_images(task_id, images)

    task_url = client.get_task_url(task_id)
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE")
    print(f"  Videos: {len(downloaded)}")
    print(f"  Frames: {total_frames}")
    print(f"  CVAT task: {task_url}")
    print("=" * 60)
