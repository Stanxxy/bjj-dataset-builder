"""Configuration loaded from environment variables / .env file."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Settings for the dataset builder."""

    cvat_url: str = os.getenv("CVAT_URL", "https://cvat.bjj-vision.com")
    cvat_username: str = os.getenv("CVAT_USERNAME", "")
    cvat_password: str = os.getenv("CVAT_PASSWORD", "")
    cvat_project_id: int = int(os.getenv("CVAT_PROJECT_ID", "0"))
    download_quality: str = os.getenv("DOWNLOAD_QUALITY", "720")
    output_dir: str = os.getenv("OUTPUT_DIR", "./dataset")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


config = Config()
