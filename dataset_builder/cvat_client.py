"""CVAT REST API client for task creation and image upload."""

import json
import os
import time

import requests
from tqdm import tqdm

from dataset_builder.config import config


class CVATClient:
    """Client for CVAT 2.x REST API."""

    def __init__(self, url=None, username=None, password=None):
        self.url = (url or config.cvat_url).rstrip("/")
        self.username = username or config.cvat_username
        self.password = password or config.cvat_password
        self.session = requests.Session()
        self._authenticate()

    def _authenticate(self):
        """Login and store auth token."""
        resp = self.session.post(
            f"{self.url}/api/auth/login",
            json={"username": self.username, "password": self.password},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"CVAT auth failed ({resp.status_code}): {resp.text}\n"
                f"Check CVAT_USERNAME and CVAT_PASSWORD in .env"
            )
        data = resp.json()
        token = data.get("key") or data.get("token")
        if not token:
            raise RuntimeError(f"No token in auth response: {data}")
        self.session.headers["Authorization"] = f"Token {token}"
        print(f"[cvat] Authenticated as {self.username}")

    def list_projects(self):
        """List all projects."""
        resp = self.session.get(f"{self.url}/api/projects")
        resp.raise_for_status()
        return resp.json().get("results", [])

    def create_task(self, name, project_id=None, labels=None):
        """Create a new task. Returns task ID."""
        payload = {"name": name}
        if project_id:
            payload["project_id"] = project_id
        if labels and not project_id:
            payload["labels"] = labels
        resp = self.session.post(f"{self.url}/api/tasks", json=payload)
        resp.raise_for_status()
        task = resp.json()
        task_id = task["id"]
        print(f"[cvat] Created task '{name}' (id={task_id})")
        return task_id

    def upload_images(self, task_id, image_paths, chunk_size=100):
        """Upload images to a task in chunks."""
        total = len(image_paths)
        print(f"[cvat] Uploading {total} images to task {task_id}...")

        for start in range(0, total, chunk_size):
            chunk = image_paths[start:start + chunk_size]
            files = []
            opened = []
            try:
                for path in chunk:
                    f = open(path, "rb")
                    opened.append(f)
                    files.append(
                        ("client_files[{}]".format(len(files)), (os.path.basename(path), f, "image/jpeg"))
                    )

                data = {"image_quality": 70}
                # First chunk sets the data, subsequent chunks append
                if start == 0:
                    resp = self.session.post(
                        f"{self.url}/api/tasks/{task_id}/data",
                        files=files,
                        data=data,
                    )
                else:
                    resp = self.session.post(
                        f"{self.url}/api/tasks/{task_id}/data",
                        files=files,
                        data=data,
                    )
                resp.raise_for_status()
            finally:
                for f in opened:
                    f.close()

            uploaded = min(start + chunk_size, total)
            print(f"[cvat] Uploaded {uploaded}/{total} images")

        # Wait for data processing
        self._wait_for_task_data(task_id)

    def _wait_for_task_data(self, task_id, timeout=300):
        """Wait until task data is processed."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = self.session.get(f"{self.url}/api/tasks/{task_id}/status")
            if resp.status_code == 200:
                status = resp.json()
                state = status.get("state", "")
                if state == "Finished":
                    print(f"[cvat] Task {task_id} data processing complete")
                    return
                if state == "Failed":
                    raise RuntimeError(f"Task data processing failed: {status}")
            time.sleep(2)
        print(f"[cvat] Warning: timed out waiting for task data processing")

    def upload_annotations(self, task_id, coco_json_path):
        """Upload COCO 1.0 annotations to a task."""
        print(f"[cvat] Uploading annotations to task {task_id}...")
        with open(coco_json_path, "rb") as f:
            resp = self.session.put(
                f"{self.url}/api/tasks/{task_id}/annotations",
                params={"format": "COCO 1.0"},
                files={"annotation_file": ("annotations.json", f, "application/json")},
            )
        if resp.status_code not in (200, 201, 202):
            raise RuntimeError(
                f"Annotation upload failed ({resp.status_code}): {resp.text}"
            )
        print(f"[cvat] Annotations uploaded to task {task_id}")

    def get_task_url(self, task_id):
        """Return the browser URL for a task."""
        return f"{self.url}/tasks/{task_id}"


def collect_images(frames_dir):
    """Collect all .jpg/.jpeg/.png files from a directory tree."""
    images = []
    for root, _, files in os.walk(frames_dir):
        for fname in sorted(files):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(os.path.join(root, fname))
    return images


def cmd_upload(args):
    """Handle the 'upload' CLI command."""
    images = collect_images(args.frames_dir)
    if not images:
        print(f"No images found in {args.frames_dir}")
        return

    print(f"Found {len(images)} images")

    project_id = args.project_id or config.cvat_project_id or None
    client = CVATClient()

    task_id = client.create_task(
        name=args.task_name,
        project_id=project_id,
    )

    client.upload_images(task_id, images, chunk_size=args.chunk_size)

    if args.annotations and os.path.exists(args.annotations):
        client.upload_annotations(task_id, args.annotations)

    task_url = client.get_task_url(task_id)
    print(f"\nDone! Task URL: {task_url}")
