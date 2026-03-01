"""Pre-download content filter using Gemini API to classify BJJ video metadata.

Classifies YouTube videos as real competition matches vs other content
(interviews, tutorials, vlogs, etc.) before downloading, using only
title, description, tags, and channel name.
"""

import json
import subprocess
import time

import requests


GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
DEFAULT_MODEL = "gemini-2.5-flash"

CLASSIFICATION_PROMPT = """\
You are a classifier for Brazilian Jiu-Jitsu (BJJ) video content.
Given metadata for one or more YouTube videos, classify each as either \
a real BJJ COMPETITION MATCH or NOT a match.

A video IS a match if:
- It shows actual competitive grappling (tournament match, competition footage)
- Title/description references: match, fight, final, semifinal, bout, \
competition, championship, weight class, submission, points, advantage, \
penalty, referee
- Common tournaments: IBJJF, ADCC, SJJIF, Abu Dhabi, Worlds, Pans, \
Europeans, Brasileiros, Copa Podio, Who's Number One, EBI

A video is NOT a match if:
- Interview, podcast, talk show, Q&A
- Instructional, tutorial, technique breakdown, "how to"
- Vlog, day-in-the-life, behind-the-scenes, documentary
- Highlight reel or compilation with heavy editing/music overlays
- Product/gear review, promotional content
- Seminar recording or class footage (not competition)

For each video, respond with a JSON object containing a "classifications" \
array. Each element must have: "video_id" (string), "is_match" (boolean), \
"confidence" (number 0-1), "reason" (short string).
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "classifications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "is_match": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["video_id", "is_match", "confidence", "reason"],
            },
        }
    },
    "required": ["classifications"],
}


def fetch_video_metadata(url):
    """Fetch full metadata for a video URL using yt-dlp (no download).

    Returns dict with title, description, channel, tags, duration, id,
    or None on failure.
    """
    cmd = [
        "yt-dlp", "-j", "--no-download", "--no-warnings", "--no-playlist",
        url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"[filter] Metadata fetch failed for {url}: {e}")
        return None

    if result.returncode != 0:
        print(f"[filter] Metadata fetch failed for {url}: {result.stderr[:200]}")
        return None

    try:
        info = json.loads(result.stdout)
        return {
            "id": info.get("id", ""),
            "url": url,
            "title": info.get("title", ""),
            "description": (info.get("description") or "")[:1000],
            "channel": info.get("channel") or info.get("uploader", ""),
            "duration": info.get("duration"),
            "thumbnail": info.get("thumbnail", ""),
            "tags": (info.get("tags") or [])[:10],
        }
    except json.JSONDecodeError:
        print(f"[filter] Could not parse metadata for {url}")
        return None


def classify_videos(videos, api_key, model=DEFAULT_MODEL):
    """Classify a batch of videos using the Gemini REST API.

    Args:
        videos: list of dicts with at least id, title; optionally
                description, channel, tags, duration.
        api_key: Gemini API key.
        model: Gemini model name.

    Returns:
        list of dicts: [{video_id, is_match, confidence, reason}, ...]

    Raises:
        requests.RequestException on HTTP errors.
        ValueError on malformed response.
    """
    # Build video descriptions for the prompt
    video_texts = []
    for i, v in enumerate(videos):
        desc = (v.get("description") or "")[:500]
        tags = ", ".join(v.get("tags") or [])
        lines = [
            f"Video {i + 1}:",
            f"  ID: {v.get('id', 'unknown')}",
            f"  Title: {v.get('title', '')}",
            f"  Channel: {v.get('channel', 'Unknown')}",
            f"  Duration: {v.get('duration', 'Unknown')}s",
        ]
        if desc:
            lines.append(f"  Description: {desc}")
        if tags:
            lines.append(f"  Tags: {tags}")
        video_texts.append("\n".join(lines))

    user_content = CLASSIFICATION_PROMPT + "\n\n" + "\n\n".join(video_texts)

    payload = {
        "contents": [{"parts": [{"text": user_content}]}],
        "generationConfig": {
            "response_mime_type": "application/json",
            "response_schema": RESPONSE_SCHEMA,
        },
    }

    url = GEMINI_API_URL.format(model=model)
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()

    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    result = json.loads(text)
    return result["classifications"]


def filter_videos(videos, api_key=None, model=DEFAULT_MODEL):
    """Filter a list of videos, keeping only likely competition matches.

    Enriches metadata if missing, classifies via Gemini, and returns
    accepted videos. Fail-open: if API key is missing or calls fail,
    all videos are returned.

    Args:
        videos: list of video dicts (from search_videos or direct URLs).
        api_key: Gemini API key. None disables filtering.
        model: Gemini model name.

    Returns:
        list of video dicts that passed the filter.
    """
    if not api_key:
        print("[filter] No GEMINI_API_KEY set, skipping content filter")
        return videos

    if not videos:
        return videos

    print(f"[filter] Classifying {len(videos)} video(s)...")

    # Enrich metadata for videos missing descriptions
    enriched = []
    for v in videos:
        if not v.get("description"):
            meta = fetch_video_metadata(v["url"])
            if meta:
                # Merge: keep original keys, add missing ones from metadata
                merged = {**meta, **{k: val for k, val in v.items() if val}}
                enriched.append(merged)
            else:
                enriched.append(v)
        else:
            enriched.append(v)

    # Batch classify (up to 10 per API call)
    batch_size = 10
    all_classifications = []

    for i in range(0, len(enriched), batch_size):
        batch = enriched[i:i + batch_size]
        try:
            results = classify_videos(batch, api_key, model)
            all_classifications.extend(results)
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else "?"
            if status == 401:
                print(f"[filter] Invalid GEMINI_API_KEY (401). "
                      f"Skipping filter, all videos will be downloaded.")
                return videos
            print(f"[filter] API error ({status}), including batch by default: {e}")
            for v in batch:
                all_classifications.append({
                    "video_id": v.get("id", ""),
                    "is_match": True,
                    "confidence": 0.0,
                    "reason": "classification_error",
                })
        except Exception as e:
            print(f"[filter] Classification failed, including batch by default: {e}")
            for v in batch:
                all_classifications.append({
                    "video_id": v.get("id", ""),
                    "is_match": True,
                    "confidence": 0.0,
                    "reason": "classification_error",
                })

        # Rate-limit between batches
        if i + batch_size < len(enriched):
            time.sleep(6)

    # Build lookup by video_id
    classification_map = {c["video_id"]: c for c in all_classifications}

    accepted = []
    for v in enriched:
        vid = v.get("id", "")
        c = classification_map.get(vid, {
            "is_match": True, "confidence": 0.0, "reason": "not_classified",
        })
        if c["is_match"]:
            accepted.append(v)
            print(f"  [filter] PASS ({c['confidence']:.0%}): {v.get('title', vid)}")
        else:
            print(f"  [filter] SKIP ({c['confidence']:.0%}): "
                  f"{v.get('title', vid)} -- {c['reason']}")

    print(f"[filter] {len(accepted)} accepted, "
          f"{len(enriched) - len(accepted)} filtered out of {len(enriched)}")
    return accepted
