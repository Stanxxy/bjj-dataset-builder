"""YouTube video search and download using yt-dlp."""

import json
import os
import subprocess
import time

from dataset_builder.config import config


def search_videos(query, max_results=10):
    """
    Search YouTube for videos matching a query.
    Returns list of dicts with url, title, duration, id.
    """
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        f"ytsearch{max_results}:{query}",
        "-j",
        "--no-warnings",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        print(f"[download] Search failed: {result.stderr}")
        return []

    videos = []
    for line in result.stdout.strip().split("\n"):
        if not line:
            continue
        try:
            info = json.loads(line)
            videos.append({
                "url": info.get("url") or f"https://www.youtube.com/watch?v={info['id']}",
                "title": info.get("title", "Unknown"),
                "duration": info.get("duration"),
                "id": info.get("id"),
                "description": info.get("description"),
                "channel": info.get("channel") or info.get("uploader"),
                "thumbnail": info.get("thumbnail"),
            })
        except json.JSONDecodeError:
            continue

    print(f"[download] Found {len(videos)} results for '{query}'")
    for v in videos:
        dur = f" ({v['duration']}s)" if v.get("duration") else ""
        print(f"  - {v['title']}{dur}")
    return videos


def download_video(url, output_dir, quality="720"):
    """
    Download a single video using yt-dlp.
    Returns path to downloaded file, or None on failure.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Use video ID as filename for dedup
    output_template = os.path.join(output_dir, "%(id)s.%(ext)s")
    format_str = (
        f"bestvideo[height<={quality}]+bestaudio/best[height<={quality}]"
    )

    cmd = [
        "yt-dlp",
        "-f", format_str,
        "--merge-output-format", "mp4",
        "-o", output_template,
        "--no-overwrites",
        "--no-warnings",
        "--progress",
        url,
    ]

    print(f"[download] Downloading: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        print(f"[download] Failed: {result.stderr[:500]}")
        return None

    # Find the downloaded file
    for fname in os.listdir(output_dir):
        if fname.endswith(".mp4"):
            path = os.path.join(output_dir, fname)
            # Check if this file was just created/modified (within last 60s)
            if os.path.getmtime(path) > time.time() - 60:
                size_mb = os.path.getsize(path) / (1024 * 1024)
                print(f"[download] Saved: {fname} ({size_mb:.1f} MB)")
                return path

    # Fallback: try to parse yt-dlp output for the filename
    for line in result.stdout.split("\n"):
        if "has already been downloaded" in line:
            # File already existed
            for fname in os.listdir(output_dir):
                if fname.endswith(".mp4"):
                    return os.path.join(output_dir, fname)
        if "Destination:" in line or "Merging" in line:
            for fname in os.listdir(output_dir):
                if fname.endswith(".mp4"):
                    return os.path.join(output_dir, fname)

    print("[download] Warning: could not determine downloaded file path")
    return None


def load_urls_file(urls_file):
    """Load URLs from a text file (one per line, # comments allowed)."""
    urls = []
    with open(urls_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def download_batch(sources, output_dir, max_per_query=5, quality="720",
                   filter_api_key=None, filter_model="gemini-2.5-flash"):
    """
    Download videos from a mix of search queries and direct URLs.
    A source starting with http is treated as a URL, otherwise as a search query.
    If filter_api_key is set, classifies videos before downloading and skips
    non-match content (interviews, tutorials, etc.).
    Returns list of downloaded file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    downloaded = []

    for source in sources:
        if source.startswith("http"):
            videos = [{"url": source, "id": None, "title": "Direct URL"}]
        else:
            # Search query
            videos = search_videos(source, max_results=max_per_query)

        # Content filter
        if filter_api_key and videos:
            from dataset_builder.content_filter import filter_videos
            videos = filter_videos(videos, api_key=filter_api_key,
                                   model=filter_model)

        for v in videos:
            path = download_video(v["url"], output_dir, quality)
            if path:
                downloaded.append(path)
            time.sleep(2)  # Rate limiting

    # Write manifest
    manifest = {
        "sources": sources,
        "downloaded": [os.path.basename(p) for p in downloaded],
        "count": len(downloaded),
        "quality": quality,
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[download] Manifest written to {manifest_path}")

    return downloaded


def cmd_download(args):
    """Handle the 'download' CLI command."""
    sources = []

    if args.urls_file:
        sources.extend(load_urls_file(args.urls_file))

    if args.query:
        sources.append(args.query)

    if not sources:
        print("Error: provide --query or --urls-file")
        return

    # Resolve filter API key: CLI flag > env var > None
    filter_api_key = getattr(args, "filter_api_key", None) or config.gemini_api_key or None
    if getattr(args, "no_filter", False):
        filter_api_key = None

    downloaded = download_batch(
        sources,
        output_dir=args.output_dir,
        max_per_query=args.max_videos,
        quality=args.quality,
        filter_api_key=filter_api_key,
        filter_model=getattr(args, "filter_model", config.gemini_model),
    )
    print(f"\n[download] Complete: {len(downloaded)} videos downloaded to {args.output_dir}")
