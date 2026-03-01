from setuptools import setup, find_packages

setup(
    name="bjj-dataset-builder",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "yt-dlp>=2024.0",
        "opencv-python-headless>=4.8",
        "numpy",
        "requests",
        "python-dotenv",
        "tqdm",
    ],
)
