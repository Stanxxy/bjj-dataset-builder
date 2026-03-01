"""CLI entry point with subcommands for the BJJ dataset builder."""

import argparse
import sys


def add_download_parser(subparsers):
    p = subparsers.add_parser("download", help="Search & download BJJ match videos")
    p.add_argument("--query", help="YouTube search query (e.g. 'IBJJF 2024 finals')")
    p.add_argument("--urls-file", help="Text file with one URL per line (skip search)")
    p.add_argument("--max-videos", type=int, default=5,
                   help="Max videos to download per query (default: 5)")
    p.add_argument("--quality", choices=["480", "720", "1080"], default="720",
                   help="Video quality (default: 720)")
    p.add_argument("--output-dir", default="./dataset/videos",
                   help="Output directory for downloaded videos")
    p.add_argument("--no-filter", action="store_true",
                   help="Disable AI content filter (download all results)")
    p.add_argument("--filter-api-key",
                   help="Gemini API key (overrides GEMINI_API_KEY env var)")
    p.add_argument("--filter-model", default="gemini-2.5-flash",
                   help="Gemini model for classification (default: gemini-2.5-flash)")


def add_extract_parser(subparsers):
    p = subparsers.add_parser("extract", help="Extract representative frames from videos")
    p.add_argument("--video-dir", help="Directory containing video files")
    p.add_argument("--video", help="Single video file path")
    p.add_argument("--output-dir", default="./dataset/frames",
                   help="Output directory for extracted frames")
    p.add_argument("--sample-interval", type=float, default=2.0,
                   help="Seconds between sampled frames (default: 2.0)")
    p.add_argument("--blur-threshold", type=float, default=100.0,
                   help="Minimum Laplacian variance (default: 100)")
    p.add_argument("--max-frames", type=int, default=500,
                   help="Max frames per video (default: 500)")


def add_import_service_parser(subparsers):
    p = subparsers.add_parser("import-service",
                              help="Import frames from tracking service output")
    p.add_argument("--tracking-dir",
                   help="Single tracking output directory")
    p.add_argument("--tracking-dirs", nargs="+",
                   help="Multiple tracking output directories")
    p.add_argument("--output-dir", default="./dataset/service_frames",
                   help="Output directory for imported frames")


def add_upload_parser(subparsers):
    p = subparsers.add_parser("upload", help="Upload frames to CVAT")
    p.add_argument("--frames-dir", required=True,
                   help="Directory containing frame images")
    p.add_argument("--task-name", required=True,
                   help="CVAT task name")
    p.add_argument("--project-id", type=int,
                   help="CVAT project ID (overrides .env)")
    p.add_argument("--annotations",
                   help="COCO JSON annotations file for pre-annotations")
    p.add_argument("--chunk-size", type=int, default=100,
                   help="Images per upload chunk (default: 100)")


def add_pipeline_parser(subparsers):
    p = subparsers.add_parser("pipeline",
                              help="Full pipeline: download -> extract -> upload")
    p.add_argument("--query", required=True,
                   help="YouTube search query")
    p.add_argument("--max-videos", type=int, default=5)
    p.add_argument("--quality", choices=["480", "720", "1080"], default="720")
    p.add_argument("--task-name", required=True, help="CVAT task name")
    p.add_argument("--project-id", type=int,
                   help="CVAT project ID (overrides .env)")
    p.add_argument("--output-dir", default="./dataset",
                   help="Root output directory")
    p.add_argument("--sample-interval", type=float, default=2.0)
    p.add_argument("--max-frames", type=int, default=500)
    p.add_argument("--no-filter", action="store_true",
                   help="Disable AI content filter (download all results)")
    p.add_argument("--filter-api-key",
                   help="Gemini API key (overrides GEMINI_API_KEY env var)")
    p.add_argument("--filter-model", default="gemini-2.5-flash",
                   help="Gemini model for classification (default: gemini-2.5-flash)")


def main():
    parser = argparse.ArgumentParser(
        prog="dataset_builder",
        description="BJJ Detection Dataset Builder — download videos, extract frames, upload to CVAT",
    )
    subparsers = parser.add_subparsers(dest="command")

    add_download_parser(subparsers)
    add_extract_parser(subparsers)
    add_import_service_parser(subparsers)
    add_upload_parser(subparsers)
    add_pipeline_parser(subparsers)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "download":
        from dataset_builder.downloader import cmd_download
        cmd_download(args)

    elif args.command == "extract":
        from dataset_builder.frame_extractor import cmd_extract
        cmd_extract(args)

    elif args.command == "import-service":
        from dataset_builder.service_importer import cmd_import_service
        cmd_import_service(args)

    elif args.command == "upload":
        from dataset_builder.cvat_client import cmd_upload
        cmd_upload(args)

    elif args.command == "pipeline":
        from dataset_builder.pipeline import cmd_pipeline
        cmd_pipeline(args)


if __name__ == "__main__":
    main()
