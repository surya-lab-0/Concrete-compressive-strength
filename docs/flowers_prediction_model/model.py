import os
import random
import copy

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

# Resolve dataset path relative to current script directory or fallback
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "flowers")
DATASET_PATH = DEFAULT_DATASET_PATH if os.path.isdir(DEFAULT_DATASET_PATH) else r'C:\Users\kiran\OneDrive\Desktop\Flowers\flowers'

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
NUM_WORKERS = 2

MODEL_SAVE_PATH = "best_flower_cnn.pth"
EARLY_STOPPING_PATIENCE = 8


# ============================================================
# REPRODUCIBILITY HELPER
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# CUSTOM CNN MODEL
# ============================================================

class FlowerCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            # CNN Block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),

            # CNN Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            # CNN Block 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),

            # CNN Block 4
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Fully Connected Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    device_type = "cuda" if device.type == "cuda" else "cpu"

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device_type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=(device.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        predictions = torch.argmax(outputs, dim=1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_accuracy = 100.0 * correct / total if total > 0 else 0.0

    return epoch_loss, epoch_accuracy


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    device_type = "cuda" if device.type == "cuda" else "cpu"

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(
                device_type=device_type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_accuracy = 100.0 * correct / total if total > 0 else 0.0

    return epoch_loss, epoch_accuracy


# ============================================================
# TEST FUNCTION
# ============================================================

def test_model(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    device_type = "cuda" if device.type == "cuda" else "cpu"

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(
                device_type=device_type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    test_loss = running_loss / total if total > 0 else 0.0
    test_accuracy = 100.0 * correct / total if total > 0 else 0.0

    return test_loss, test_accuracy, all_labels, all_predictions


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def plot_and_save_confusion_matrix(cm, classes, output_path="confusion_matrix.png"):
    num_classes = len(classes)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar()

    plt.xticks(range(num_classes), classes, rotation=45)
    plt.yticks(range(num_classes), classes)
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title("Flower CNN Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(
                j, i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Confusion matrix saved to: {output_path}")


def plot_and_save_curves(train_values, val_values, metric_name, output_path):
    plt.figure(figsize=(10, 6))
    plt.plot(train_values, label=f"Training {metric_name}", linewidth=2)
    plt.plot(val_values, label=f"Validation {metric_name}", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.title(f"Flower CNN Training and Validation {metric_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"{metric_name} curve saved to: {output_path}")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("FLOWER CLASSIFICATION - CUSTOM CNN")
    print("=" * 70)
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA:", torch.version.cuda)

    print("=" * 70)

    # Validate dataset path
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset path does not exist: {DATASET_PATH}\n"
            f"Please verify that the 'flowers' folder is located in the project directory."
        )

    # --------------------------------------------------------
    # TRANSFORMS
    # --------------------------------------------------------
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------
    print(f"\nLoading dataset from: {DATASET_PATH}")
    train_dataset_full = datasets.ImageFolder(DATASET_PATH, transform=train_transform)
    val_test_dataset_full = datasets.ImageFolder(DATASET_PATH, transform=val_test_transform)

    classes = train_dataset_full.classes
    num_classes = len(classes)

    print("\nClasses:")
    for index, class_name in enumerate(classes):
        print(f"  {index}: {class_name}")

    print(f"\nNumber of classes: {num_classes}")
    print(f"Total images: {len(train_dataset_full)}")

    if num_classes != 5:
        print(f"\nWARNING: Expected 5 classes, but found {num_classes} classes.")

    # --------------------------------------------------------
    # SPLIT DATASET
    # --------------------------------------------------------
    generator = torch.Generator()
    generator.manual_seed(SEED)
    indices = torch.randperm(len(train_dataset_full), generator=generator).tolist()
    total_size = len(indices)

    train_size = int(TRAIN_RATIO * total_size)
    val_size = int(VAL_RATIO * total_size)
    test_size = total_size - train_size - val_size

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_test_dataset_full, val_indices)
    test_dataset = Subset(val_test_dataset_full, test_indices)

    print("\n" + "=" * 70)
    print("DATASET SPLIT")
    print("=" * 70)
    print(f"Total images:      {total_size}")
    print(f"Training images:   {len(train_dataset)} ({len(train_dataset) / total_size * 100:.2f}%)")
    print(f"Validation images: {len(val_dataset)} ({len(val_dataset) / total_size * 100:.2f}%)")
    print(f"Testing images:    {len(test_dataset)} ({len(test_dataset) / total_size * 100:.2f}%)")
    print("=" * 70)

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------
    use_cuda = (device.type == "cuda")
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_cuda,
        persistent_workers=(NUM_WORKERS > 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_cuda,
        persistent_workers=(NUM_WORKERS > 0)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_cuda,
        persistent_workers=(NUM_WORKERS > 0)
    )

    # --------------------------------------------------------
    # MODEL INITIALIZATION
    # --------------------------------------------------------
    model = FlowerCNN(num_classes=num_classes).to(device)

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 70)
    print("MODEL INFORMATION")
    print("=" * 70)
    print(f"Total parameters:     {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print("=" * 70)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda" if use_cuda else "cpu",
        enabled=use_cuda
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    best_validation_accuracy = 0.0
    best_model_state = None
    patience_counter = 0

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_accuracy = validate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_accuracy)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"LR: {current_lr:.7f} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

        # Save Best Model
        if val_accuracy > best_validation_accuracy:
            best_validation_accuracy = val_accuracy
            best_model_state = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "validation_accuracy": val_accuracy,
                },
                MODEL_SAVE_PATH
            )
            print(f"   --> Best model saved: {val_accuracy:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early Stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # Restore best weights for final evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation accuracy: {best_validation_accuracy:.2f}%")
    print(f"Model saved as:           {MODEL_SAVE_PATH}")

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)

    test_loss, test_accuracy, all_labels, all_predictions = test_model(
        model, test_loader, criterion, device
    )

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT")
    print("=" * 70)
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=classes,
            digits=4,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX & PLOTS
    # --------------------------------------------------------
    cm = confusion_matrix(all_labels, all_predictions, labels=list(range(num_classes)))
    plot_and_save_confusion_matrix(cm, classes, "confusion_matrix.png")
    plot_and_save_curves(train_accuracies, val_accuracies, "Accuracy (%)", "accuracy_curve.png")
    plot_and_save_curves(train_losses, val_losses, "Loss", "loss_curve.png")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Classes              : {num_classes}")
    print(f"Total images         : {total_size}")
    print(f"Training images      : {len(train_dataset)}")
    print(f"Validation images    : {len(val_dataset)}")
    print(f"Testing images       : {len(test_dataset)}")
    print(f"Best validation acc  : {best_validation_accuracy:.2f}%")
    print(f"Final test accuracy  : {test_accuracy:.2f}%")
    print(f"Model file           : {MODEL_SAVE_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()