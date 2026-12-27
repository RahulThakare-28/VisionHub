"""
Training, validation, and testing pipeline for DenoisingAutoencoderUNet.

Flow:
    Clean images
        |
        v
    Split into train / validation / test
        |
        v
    Generate noisy input from each clean image
        |
        v
    (noisy_image, clean_image)
        |
        v
    U-Net training -> validation -> test evaluation
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn

#------------------Import Error Handling with Try-Catch --------------------------------------
try:
    from .config import (
        BATCH_SIZE,
        EPOCHS,
        IMAGE_SIZE,
        LEARNING_RATE,
        NOISE_SIGMA,
        NUM_WORKERS,
        OUTPUT_DIR,
        PROCESSED_IMAGE_DIR,
        RANDOM_SEED,
        RAW_IMAGE_DIR,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from .dataset import CleanImageDataset, create_dataloaders, split_dataset
    from .denoising_autoencoder import DenoisingAutoencoderUNet # Model architecture
    from .image_restoration_data_preprocessing import DAEDataPreprocessing
except ImportError:
    from config import ( 
        BATCH_SIZE,
        EPOCHS,
        IMAGE_SIZE,
        LEARNING_RATE,
        NOISE_SIGMA,
        NUM_WORKERS,
        OUTPUT_DIR,
        PROCESSED_IMAGE_DIR,
        RANDOM_SEED,
        RAW_IMAGE_DIR,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from dataset import CleanImageDataset, create_dataloaders, split_dataset
    from denoising_autoencoder import DenoisingAutoencoderUNet
    from image_restoration_data_preprocessing import DAEDataPreprocessing
#----------------------------------------------------------------------------------

def save_json(data, filepath):
    """Saves a dictionary as a formatted JSON file."""
    with open(filepath, "w") as file:
        json.dump(data, file, indent=4)


def compute_psnr(predictions, targets):
    """Computes average PSNR (dB) for images expected in [0, 1]."""
    preds = torch.clamp(predictions, 0.0, 1.0)
    mse = torch.mean((preds - targets) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))
    return psnr.mean().item()


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Runs one training epoch and returns the average MSE loss."""
    model.train()
    running_loss = 0.0

    for noisy_images, clean_images in loader:
        noisy_images = noisy_images.to(device)
        clean_images = clean_images.to(device)

        optimizer.zero_grad()
        outputs = model(noisy_images)
        loss = criterion(outputs, clean_images)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * noisy_images.size(0)

    return running_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    """Evaluates the model and returns (average_mse_loss, average_psnr_db)."""
    model.eval()
    running_loss = 0.0
    running_psnr = 0.0

    with torch.no_grad():
        for noisy_images, clean_images in loader:
            noisy_images = noisy_images.to(device)
            clean_images = clean_images.to(device)

            outputs = model(noisy_images)
            loss = criterion(outputs, clean_images)

            batch_size = noisy_images.size(0)
            running_loss += loss.item() * batch_size
            running_psnr += compute_psnr(outputs, clean_images) * batch_size

    dataset_size = len(loader.dataset)
    return running_loss / dataset_size, running_psnr / dataset_size


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs, device, output_dir):
    """Trains the model, saves the best checkpoint, and stores training history."""
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    best_model_path = output_dir / "best_model.pth"
    history_path = output_dir / "training_history.json"

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
    }
    best_val_loss = float("inf")

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_psnr = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val PSNR: {val_psnr:.2f} dB"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

    save_json(history, history_path)
    print("Training completed!")

    return best_val_loss, best_model_path

#---------------- It read command-line arguments--------------------------------
"""
it take values like epochs or other at CLI  and if not provided used defualt value from config.py
"""
def parse_args():
    parser = argparse.ArgumentParser(description="Train DenoisingAutoencoderUNet.")
    parser.add_argument("--preprocess", action="store_true", help="Preprocess raw images before training.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate.")
    parser.add_argument("--sigma", type=float, default=NOISE_SIGMA, help="Gaussian noise std in [0, 1].")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory to save model and logs.")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Clean images
    if args.preprocess or not PROCESSED_IMAGE_DIR.exists():
        print(f"Running preprocessing: {RAW_IMAGE_DIR} -> {PROCESSED_IMAGE_DIR}")
        preprocessor = DAEDataPreprocessing(RAW_IMAGE_DIR, PROCESSED_IMAGE_DIR, IMAGE_SIZE)
        preprocessor.preprocess()

    clean_dataset = CleanImageDataset(PROCESSED_IMAGE_DIR)
    print(f"Total clean images: {len(clean_dataset)}")

    # 2. Split into train / validation / test
    train_clean, val_clean, test_clean = split_dataset(
        clean_dataset,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        seed=RANDOM_SEED,
    )
    print(f"Splits -> Train: {len(train_clean)}, Val: {len(val_clean)}, Test: {len(test_clean)}")

    # 3 & 4. Generate noisy input and pair as (noisy_image, clean_image)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_clean,
        val_clean,
        test_clean,
        batch_size=args.batch_size,
        sigma=args.sigma,
        num_workers=NUM_WORKERS,
    )

    # 5. U-Net training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DenoisingAutoencoderUNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss, best_model_path = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        output_dir=args.output_dir,
    )

    # Evaluate best checkpoint on test set
    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    test_loss, test_psnr = evaluate(model, test_loader, criterion, device)

    evaluation = {
        "test_loss": test_loss,
        "test_psnr": test_psnr,
        "best_val_loss": best_val_loss,
    }
    save_json(evaluation, Path(args.output_dir) / "evaluation.json")
    print(f"Test Loss: {test_loss:.6f} | Test PSNR: {test_psnr:.2f} dB")


if __name__ == "__main__":
    main()
