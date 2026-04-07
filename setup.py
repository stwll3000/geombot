"""Setup script for GD AI Bot."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = (
    readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""
)

setup(
    name="gd-ai-bot",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="AI agent that learns to play Geometry Dash using reinforcement learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/gd-ai-bot",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Games/Entertainment",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "stable-baselines3[extra]>=2.0.0",
        "gymnasium>=0.29.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "mss>=9.0.0",
        "pynput>=1.7.6",
        "tensorboard>=2.14.0",
        "wandb>=0.15.0",
        "pytest>=7.4.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0.0",
        "tqdm>=4.66.0",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
        "pillow>=10.0.0",
    ],
    extras_require={
        "dev": [
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "windows": [
            "dxcam>=0.0.5",
            "pywin32>=306",
            "pymem>=1.13.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "gd-train=scripts.train:main",
            "gd-evaluate=scripts.evaluate:main",
        ],
    },
)
