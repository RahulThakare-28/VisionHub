"""Preprocesses raw clean images into fixed-size RGB PNG files."""

import os
from pathlib import Path

from PIL import Image

try:
    from .config import (
        IMAGE_SIZE,
        PROCESSED_IMAGE_DIR,
        RAW_IMAGE_DIR,
        SUPPORTED_FORMATS,
    )
except ImportError:
    from config import (
        IMAGE_SIZE,
        PROCESSED_IMAGE_DIR,
        RAW_IMAGE_DIR,
        SUPPORTED_FORMATS,
    )

# it explore dir and resize the image then save in dir. 
class DAEDataPreprocessing:
    """Resizes raw images to a fixed size and saves them as RGB PNG files."""

    def __init__(self, image_dir=RAW_IMAGE_DIR, output_dir=PROCESSED_IMAGE_DIR, image_size=IMAGE_SIZE):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        os.makedirs(self.output_dir, exist_ok=True)

    def preprocess(self, overwrite=False):
        """Processes all supported images in image_dir and saves PNGs to output_dir."""
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Raw image directory not found: {self.image_dir}")

        image_files = sorted(
            file for file in os.listdir(self.image_dir)
            if file.lower().endswith(SUPPORTED_FORMATS)
        )

        processed_count = 0
        skipped_count = 0

        for index, filename in enumerate(image_files, start=1):
            input_path = self.image_dir / filename
            output_path = self.output_dir / f"{Path(filename).stem}.png"

            if output_path.exists() and not overwrite:
                skipped_count += 1
                continue

            with Image.open(input_path) as image:
                image = image.convert("RGB")
                image = image.resize(self.image_size, Image.Resampling.LANCZOS)
                image.save(output_path)

            processed_count += 1
            if processed_count % 100 == 0 or index == len(image_files):
                print(f"Progress: {index}/{len(image_files)} | Saved: {processed_count} | Skipped: {skipped_count}")

        print(f"Preprocessing completed! Saved: {processed_count}, Skipped: {skipped_count}")
        return processed_count


if __name__ == "__main__":
    preprocessor = DAEDataPreprocessing()
    preprocessor.preprocess()
