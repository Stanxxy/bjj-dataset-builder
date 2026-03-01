# BJJ Detection Dataset Builder

Download BJJ match videos, extract quality frames, and upload to CVAT for annotation.

## Setup

```bash
# Install dependencies
pip install -e .

# yt-dlp must be available on PATH (for video downloading)
# https://github.com/yt-dlp/yt-dlp

# Copy and fill in your CVAT credentials
cp .env.example .env
```

### `.env` configuration

```
CVAT_URL=https://cvat.bjj-vision.com
CVAT_USERNAME=your_username
CVAT_PASSWORD=your_password
CVAT_PROJECT_ID=123
GEMINI_API_KEY=your_gemini_api_key
```

- CVAT credentials are only required for the `upload` and `pipeline` commands.
- `GEMINI_API_KEY` enables the content filter (optional). Get one at https://aistudio.google.com/apikey

## Usage

### Full pipeline

Downloads videos, extracts frames, and uploads to CVAT in one step:

```bash
python -m dataset_builder pipeline \
  --query "IBJJF 2024 finals" \
  --task-name "ibjjf-2024-finals" \
  --max-videos 5 \
  --quality 720
```

### Content filter

When `GEMINI_API_KEY` is set, the `download` and `pipeline` commands automatically
classify videos before downloading using Gemini. Only real competition match footage
is downloaded; interviews, tutorials, vlogs, and podcasts are skipped.

The filter uses YouTube metadata (title, description, tags, channel) and does not
download the video to classify it, keeping costs minimal.

```bash
# Disable the filter for a specific run
python -m dataset_builder download --query "IBJJF 2024" --no-filter

# Use a different Gemini model
python -m dataset_builder download --query "IBJJF 2024" --filter-model gemini-2.0-flash

# Pass an API key directly (overrides .env)
python -m dataset_builder download --query "IBJJF 2024" --filter-api-key AIza...
```

If no API key is configured, the filter is silently skipped and all results are downloaded.

### Individual commands

**Download videos:**

```bash
# Search YouTube
python -m dataset_builder download --query "IBJJF 2024 finals" --max-videos 5

# From a file of URLs (one per line)
python -m dataset_builder download --urls-file urls.txt

# Options
#   --quality       480 | 720 | 1080  (default: 720)
#   --output-dir    ./dataset/videos
#   --no-filter     Disable AI content filter
#   --filter-model  Gemini model name (default: gemini-2.5-flash)
```

**Extract frames:**

```bash
# From a directory of videos
python -m dataset_builder extract --video-dir ./dataset/videos

# From a single video
python -m dataset_builder extract --video match.mp4

# Options
#   --sample-interval 2.0   Seconds between sampled frames
#   --blur-threshold  100   Minimum sharpness (Laplacian variance)
#   --max-frames      500   Max frames per video
#   --output-dir      ./dataset/frames
```

Extraction detects scene cuts, samples uniformly between them, rejects blurry/dark frames, and deduplicates via perceptual hashing.

**Upload to CVAT:**

```bash
python -m dataset_builder upload \
  --frames-dir ./dataset/frames \
  --task-name "my-task" \
  --project-id 123

# Optionally attach pre-annotations
#   --annotations annotations.json   COCO JSON file
#   --chunk-size  100                 Images per upload batch
```

**Import from tracking service:**

If you have tracking output directories containing `detections.json` (and optionally `verified_boxes.json`):

```bash
python -m dataset_builder import-service \
  --tracking-dir ./tracking_output/run1

# Or multiple directories at once
python -m dataset_builder import-service \
  --tracking-dirs ./run1 ./run2 ./run3

# Options
#   --output-dir ./dataset/service_frames
```

This extracts the detection frame from each run and generates COCO annotations from verified bounding boxes. The output can then be uploaded to CVAT with `upload --annotations`.

## Project structure

```
dataset_builder/
  cli.py              CLI entry point and argument parsing
  config.py           Environment-based configuration
  content_filter.py   Pre-download video classification via Gemini API
  downloader.py       YouTube search and download via yt-dlp
  frame_extractor.py  Scene-cut detection, quality filtering, dedup
  service_importer.py Import frames from tracking service output
  cvat_client.py      CVAT REST API client
  pipeline.py         Full download -> extract -> upload pipeline
```

## Requirements

- Python 3.10+
- `yt-dlp` on PATH
- OpenCV, NumPy, requests, python-dotenv, tqdm (installed via `pip install -e .`)
