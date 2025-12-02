"""
EECS 445 - Introduction to Machine Learning
Winter 2025 - Project 2

Train Challenge - Transfer Learning from Source Model
    Combines best practices from Parts 1-4:
    - Transfer learning from Source model (Part 3)
    - Data augmentation (to combat overfitting)
    - Right-sized architecture (39K params)
    Usage: python train_challenge.py
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
import random

from dataset import get_train_val_test_datasets
from model.challenge import Challenge
from model.source import Source
from train_common import evaluate_epoch, early_stopping, restore_checkpoint, save_checkpoint, train_epoch
from utils import config, set_random_seed, make_training_plot
from torch.utils.data import DataLoader


def augment_image(img):
    """
    Apply random augmentation to image (numpy array in C, H, W format).
    Img is already standardized, so we work directly on standardized values.
    """
    img = img.copy()

    # Horizontal flip (50% chance)
    if random.random() > 0.5:
        img = np.flip(img, axis=2).copy()

    # Random rotation (-20 to 20 degrees) - more aggressive
    if random.random() > 0.2:
        angle = random.uniform(-20, 20)
        for c in range(img.shape[0]):
            img[c] = ndimage.rotate(img[c], angle, reshape=False, order=1)

    # Random brightness adjustment - wider range
    if random.random() > 0.2:
        brightness = random.uniform(0.85, 1.15)
        img = img * brightness

    # Random contrast adjustment - wider range
    if random.random() > 0.2:
        contrast = random.uniform(0.85, 1.15)
        mean = img.mean(axis=(1, 2), keepdims=True)
        img = (img - mean) * contrast + mean

    return img


def main():
    set_random_seed()

    # Load datasets BEFORE creating loaders
    print("Loading datasets...")
    tr, va, te, standardizer = get_train_val_test_datasets(task="target")

    print(f"Original training set size: {len(tr.X)}")

    # 2️⃣ Apply data augmentation (back to 3x)
    print("Applying data augmentation...")
    augmented_X = [tr.X]  # Start with original data
    augmented_y = [tr.y]

    # Create 2 augmented versions (total 3x data)
    for aug_round in range(2):
        print(f"  Creating augmentation round {aug_round + 1}/2...")
        aug_batch = []
        for img in tr.X:
            img_aug = augment_image(img)
            aug_batch.append(img_aug)

        augmented_X.append(np.array(aug_batch))
        augmented_y.append(tr.y.copy())

    # Combine original + augmented
    tr.X = np.concatenate(augmented_X, axis=0)
    tr.y = np.concatenate(augmented_y, axis=0)

    print(f"Augmented training set size: {len(tr.X)} (3x original)")

    # Create data loaders
    tr_loader = DataLoader(tr, batch_size=config("challenge.batch_size"), shuffle=True)
    va_loader = DataLoader(va, batch_size=config("challenge.batch_size"), shuffle=False)
    te_loader = DataLoader(te, batch_size=config("challenge.batch_size"), shuffle=False)

    # 4️⃣ Create model and load Source model weights (Transfer Learning)
    model = Challenge()

    # Load pretrained Source model weights
    print("\n" + "="*60)
    print("TRANSFER LEARNING: Loading Source model weights...")
    print("="*60)

    source_model = Source()
    source_model, _, _ = restore_checkpoint(
        source_model,
        config("source.checkpoint"),
        force=True
    )

    # Transfer convolutional layer weights
    print("✓ Transferring conv1 weights...")
    model.conv1.load_state_dict(source_model.conv1.state_dict())

    print("✓ Transferring conv2 weights...")
    model.conv2.load_state_dict(source_model.conv2.state_dict())

    print("✓ Transferring conv3 weights...")
    model.conv3.load_state_dict(source_model.conv3.state_dict())

    # Fine-tune all layers (Part 3 showed freeze=0 gave best results: 0.7672)
    print("\n✓ Fine-tuning ALL layers (freeze_layers=0 strategy)")
    print("✓ All conv layers and fc1 are trainable")
    print("="*60 + "\n")

    # Loss and optimizer
    criterion = torch.nn.CrossEntropyLoss()

    # Lower LR for fine-tuning pretrained weights (prevents catastrophic forgetting)
    # Optimal weight decay (0.05) - best configuration from experiments
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.05)

    # Restore checkpoint if exists
    print("Loading challenge checkpoint...")
    model, start_epoch, stats = restore_checkpoint(model, config("challenge.checkpoint"))

    axes = make_training_plot()

    # Evaluate the initialized model
    evaluate_epoch(
        axes,
        tr_loader,
        va_loader,
        te_loader,
        model,
        criterion,
        start_epoch,
        stats,
        include_test=True,
    )

    # Early stopping setup (from Part 3)
    prev_val_loss = stats[0][1]
    patience = 5  # Same as Part 3
    curr_patience = 0

    # Training loop
    epoch = start_epoch
    while curr_patience < patience:
        # Train model
        train_epoch(tr_loader, model, criterion, optimizer)

        # Evaluate model
        evaluate_epoch(
            axes,
            tr_loader,
            va_loader,
            te_loader,
            model,
            criterion,
            epoch + 1,
            stats,
            include_test=True,
        )

        # Save model parameters
        save_checkpoint(model, epoch + 1, config("challenge.checkpoint"), stats)

        # Updates early stopping parameters
        curr_patience, prev_val_loss = early_stopping(stats, curr_patience, prev_val_loss)

        epoch += 1

    print("Finished Training")

    # Save final training plot
    plt.savefig("challenge_training_plot.png", dpi=200)
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
