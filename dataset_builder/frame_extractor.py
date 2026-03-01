"""Smart frame extraction from videos with scene-cut detection, quality filtering, and dedup."""

import json
import os

import cv2
import numpy as np
from tqdm import tqdm


class PerceptualHasher:
    """DCT-based perceptual hashing for near-duplicate detection."""

    def __init__(self, hash_size=16, threshold=10):
        self.hash_size = hash_size
        self.threshold = threshold
        self.hashes = []

    def compute(self, frame):
        """Compute perceptual hash as a 64-bit integer."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        resized = cv2.resize(gray, (self.hash_size, self.hash_size), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(np.float32(resized))
        # Take top-left 8x8 block (low frequencies)
        low_freq = dct[:8, :8]
        median = np.median(low_freq)
        bits = (low_freq > median).flatten()
        # Pack into integer
        h = 0
        for bit in bits:
            h = (h << 1) | int(bit)
        return h

    @staticmethod
    def hamming(h1, h2):
        """Hamming distance between two hashes."""
        x = h1 ^ h2
        count = 0
        while x:
            count += 1
            x &= x - 1
        return count

    def is_duplicate(self, frame):
        """Check if frame is a near-duplicate of any previously seen frame."""
        h = self.compute(frame)
        for existing in self.hashes:
            if self.hamming(h, existing) < self.threshold:
                return True
        self.hashes.append(h)
        return False


def assess_frame_quality(frame, blur_threshold=100.0):
    """
    Assess frame quality. Returns dict with metrics and acceptance flag.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Blur detection via Laplacian variance
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness (mean luma)
    brightness = float(np.mean(gray))

    # Edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.sum(edges > 0)) / (h * w)

    is_acceptable = (
        blur_score >= blur_threshold
        and 20 < brightness < 240
        and edge_density > 0.01
    )

    return {
        "blur_score": round(blur_score, 1),
        "brightness": round(brightness, 1),
        "edge_density": round(edge_density, 4),
        "is_acceptable": is_acceptable,
    }


def detect_scene_cuts(video_path, threshold=0.6):
    """
    Detect scene cut frame indices using histogram correlation.
    Returns list of frame indices where cuts occur.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    cuts = [0]  # Always include frame 0
    prev_hist = None

    # Sample every 5 frames for speed (scene cuts are coarse)
    sample_step = max(1, int(fps / 6))

    for idx in range(0, total, sample_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

        if prev_hist is not None:
            score = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            if score < threshold:
                cuts.append(idx)

        prev_hist = hist

    cap.release()
    return cuts


def extract_frames(video_path, output_dir, sample_interval=2.0,
                   blur_threshold=100.0, max_frames=500, hasher=None):
    """
    Extract representative frames from a video.

    Strategy:
    1. Find scene cuts
    2. Sample uniformly between cuts
    3. Filter by quality
    4. Dedup via perceptual hash

    Returns list of dicts with frame info.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    frame_dir = os.path.join(output_dir, video_name)
    os.makedirs(frame_dir, exist_ok=True)

    print(f"[extract] Processing: {video_path}")
    print(f"[extract] {total} frames, {fps:.1f} fps, {width}x{height}")

    # Step 1: Find scene cuts
    print("[extract] Detecting scene cuts...")
    cuts = detect_scene_cuts(video_path)
    print(f"[extract] Found {len(cuts)} scene boundaries")

    # Step 2: Build candidate frame indices
    frame_interval = max(1, int(fps * sample_interval))
    candidates = set()

    # Always include frames right after scene cuts
    for cut_idx in cuts:
        candidates.add(cut_idx)

    # Uniform sampling between cuts
    for i in range(len(cuts)):
        start = cuts[i]
        end = cuts[i + 1] if i + 1 < len(cuts) else total
        for idx in range(start, end, frame_interval):
            candidates.add(idx)

    candidates = sorted(candidates)
    print(f"[extract] {len(candidates)} candidate frames")

    # Step 3 & 4: Quality filter + dedup
    if hasher is None:
        hasher = PerceptualHasher()

    cap = cv2.VideoCapture(video_path)
    accepted = []
    log = []

    for idx in tqdm(candidates, desc="Extracting", unit="frame"):
        if len(accepted) >= max_frames:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        quality = assess_frame_quality(frame, blur_threshold)

        entry = {"frame_idx": idx, "timestamp": round(idx / fps, 2), **quality}

        if not quality["is_acceptable"]:
            entry["status"] = "rejected_quality"
            log.append(entry)
            continue

        if hasher.is_duplicate(frame):
            entry["status"] = "rejected_duplicate"
            log.append(entry)
            continue

        # Save frame
        fname = f"frame_{idx:06d}.jpg"
        fpath = os.path.join(frame_dir, fname)
        cv2.imwrite(fpath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        entry["status"] = "accepted"
        entry["filename"] = fname
        accepted.append(entry)
        log.append(entry)

    cap.release()

    # Write extraction log
    log_data = {
        "video": video_path,
        "fps": fps,
        "total_frames": total,
        "resolution": [width, height],
        "scene_cuts": cuts,
        "candidates_count": len(candidates),
        "accepted_count": len(accepted),
        "rejected_quality": sum(1 for e in log if e.get("status") == "rejected_quality"),
        "rejected_duplicate": sum(1 for e in log if e.get("status") == "rejected_duplicate"),
        "frames": accepted,
    }
    log_path = os.path.join(frame_dir, "extraction_log.json")
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)

    print(f"[extract] Accepted {len(accepted)} frames from {video_path}")
    print(f"[extract] Saved to {frame_dir}")

    return accepted


def cmd_extract(args):
    """Handle the 'extract' CLI command."""
    videos = []

    if args.video:
        videos.append(args.video)

    if args.video_dir:
        for fname in sorted(os.listdir(args.video_dir)):
            if fname.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".webm")):
                videos.append(os.path.join(args.video_dir, fname))

    if not videos:
        print("Error: provide --video or --video-dir")
        return

    print(f"[extract] Processing {len(videos)} video(s)")

    # Share hasher across videos for cross-video dedup
    hasher = PerceptualHasher()
    total_frames = 0

    for video_path in videos:
        accepted = extract_frames(
            video_path,
            output_dir=args.output_dir,
            sample_interval=args.sample_interval,
            blur_threshold=args.blur_threshold,
            max_frames=args.max_frames,
            hasher=hasher,
        )
        total_frames += len(accepted)

    print(f"\n[extract] Complete: {total_frames} frames from {len(videos)} video(s)")
    print(f"[extract] Output: {args.output_dir}")
