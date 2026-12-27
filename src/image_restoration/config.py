"""Default configuration for the image restoration (denoising) pipeline."""

from pathlib import Path

# Project root: d:\GitHub\VisionHub
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Directories
RAW_IMAGE_DIR = PROJECT_ROOT / "rawdata" / "Flickr2K"
PROCESSED_IMAGE_DIR = PROJECT_ROOT / "processeddata" / "Flickr2K"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "image_restoration"

# Preprocessing
IMAGE_SIZE = (256, 256)
SUPPORTED_FORMATS = (".png", ".jpg", ".jpeg", ".bmp")

# Dataset & noise settings
NOISE_SIGMA = 25 / 255
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
RANDOM_SEED = 42

# Training hyperparameters
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_WORKERS = 0
