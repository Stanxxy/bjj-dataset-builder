"""Import frames from existing tracking service output.

The tracking service produces:
  - detections.json: YOLO26 detection with video path, frame index, video size
  - verified_boxes.json: Human-verified bounding boxes [{box: [x1,y1,x2,y2], track_id: N}]

These verified frames are gold-standard annotations ideal for fine-tuning.
"""

import json
import os

import cv2


def import_tracking_run(tracking_dir, output_dir):
    """
    Import a single tracking run's detection frame with verified annotations.

    Returns dict with imported frame info, or None on failure.
    """
    detections_path = os.path.join(tracking_dir, "detections.json")
    verified_path = os.path.join(tracking_dir, "verified_boxes.json")

    if not os.path.exists(detections_path):
        print(f"[import] Skipping {tracking_dir}: no detections.json")
        return None

    with open(detections_path) as f:
        detections = json.load(f)

    video_path = detections.get("video", "")
    frame_idx = detections.get("frame_idx", 0)
    video_size = detections.get("video_size", [0, 0])

    # Resolve video path (may be relative to tracking dir)
    if not os.path.isabs(video_path):
        video_path = os.path.normpath(os.path.join(tracking_dir, video_path))

    if not os.path.exists(video_path):
        print(f"[import] Skipping {tracking_dir}: video not found at {video_path}")
        return None

    # Extract the detection frame
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"[import] Skipping {tracking_dir}: could not read frame {frame_idx}")
        return None

    h, w = frame.shape[:2]

    # Save frame
    os.makedirs(output_dir, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(tracking_dir))
    frame_filename = f"service_{run_name}_f{frame_idx:06d}.jpg"
    frame_path = os.path.join(output_dir, frame_filename)
    cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    result = {
        "source_dir": tracking_dir,
        "video": video_path,
        "frame_idx": frame_idx,
        "filename": frame_filename,
        "width": w,
        "height": h,
        "annotations": [],
    }

    # Load verified boxes if available
    if os.path.exists(verified_path):
        with open(verified_path) as f:
            verified = json.load(f)
        for vbox in verified:
            box = vbox.get("box", [])
            if len(box) == 4:
                x1, y1, x2, y2 = box
                result["annotations"].append({
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_coco": [x1, y1, x2 - x1, y2 - y1],  # [x, y, w, h]
                    "category": "person",
                    "track_id": vbox.get("track_id"),
                })
        print(f"[import] {frame_filename}: {len(result['annotations'])} verified boxes")
    else:
        # Fall back to detections (unverified)
        for person in detections.get("persons", []):
            box = person.get("box", [])
            if len(box) == 4:
                x1, y1, x2, y2 = box
                result["annotations"].append({
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_coco": [x1, y1, x2 - x1, y2 - y1],
                    "category": "person",
                    "track_id": person.get("track_id"),
                    "confidence": person.get("confidence"),
                })
        print(f"[import] {frame_filename}: {len(result['annotations'])} detected boxes (unverified)")

    return result


def build_coco_from_imports(imports, output_dir):
    """
    Build a COCO JSON from imported service frames.
    Saves annotations.json alongside the frames.
    """
    coco = {
        "info": {"description": "BJJ Dataset - Service Verified Frames"},
        "licenses": [],
        "categories": [{"id": 1, "name": "person", "supercategory": "human"}],
        "images": [],
        "annotations": [],
    }

    image_id = 1
    ann_id = 1

    for imp in imports:
        if imp is None:
            continue

        coco["images"].append({
            "id": image_id,
            "file_name": imp["filename"],
            "width": imp["width"],
            "height": imp["height"],
        })

        for ann in imp["annotations"]:
            bbox = ann["bbox_coco"]
            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [round(c, 1) for c in bbox],
                "area": round(bbox[2] * bbox[3], 1),
                "iscrowd": 0,
            })
            ann_id += 1

        image_id += 1

    ann_path = os.path.join(output_dir, "annotations.json")
    with open(ann_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"[import] COCO annotations: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} boxes -> {ann_path}")
    return ann_path


def cmd_import_service(args):
    """Handle the 'import-service' CLI command."""
    dirs = []

    if args.tracking_dir:
        dirs.append(args.tracking_dir)

    if args.tracking_dirs:
        dirs.extend(args.tracking_dirs)

    if not dirs:
        print("Error: provide --tracking-dir or --tracking-dirs")
        return

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    imports = []
    for d in dirs:
        result = import_tracking_run(d, output_dir)
        imports.append(result)

    # Build COCO annotations
    valid = [i for i in imports if i is not None]
    if valid:
        build_coco_from_imports(valid, output_dir)
        print(f"\n[import] Complete: {len(valid)} frames imported to {output_dir}")
        print(f"[import] Use 'upload --frames-dir {output_dir} "
              f"--annotations {output_dir}/annotations.json' to upload to CVAT")
    else:
        print("[import] No frames imported")
