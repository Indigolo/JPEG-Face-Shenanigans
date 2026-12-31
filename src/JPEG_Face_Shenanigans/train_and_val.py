import argparse

from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
from peft import LoraConfig, get_peft_model

# Sets already combined here
from .splits import train_dataset, val_dataset, test_dataset
from .jpeg_augmentation_dataset import JpegAugmentationDataset

BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


## Init
def init_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    n_features = model.fc.in_features
    model.fc = nn.Linear(n_features, 2)

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=r"layer4\.\d+\.conv[12]",
        modules_to_save=["fc"],
    )

    return get_peft_model(model, lora)


## Training /w frozen backbone
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        batch_loss = criterion(outputs, labels)

        batch_loss.backward()
        optimizer.step()

        loss += batch_loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return (loss / total), (correct / total)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    for images, labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()

        outputs = model(images)
        batch_loss = criterion(outputs, labels)

        loss += batch_loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    print("True labels:", all_labels)
    print("Predictions:", all_predictions)

    return (loss / total), (correct / total)


def train_and_val(batch_size, save_path=None, train_comp_levels=None):
    if save_path is None:
        save_path = "best_resnet18.pth"

    train_loader = DataLoader(
        JpegAugmentationDataset(train_dataset, comp_levels=train_comp_levels),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        JpegAugmentationDataset(
            val_dataset, comp_levels=[-1]
        ),  # only use for normalization
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = init_model().to(device)

    ## Loss & optimizer
    criterion = nn.CrossEntropyLoss()

    train_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(train_params, lr=1e-3, weight_decay=1e-4)

    best_val_loss = float("inf")

    for epoch in tqdm(range(EPOCHS)):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # Best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(model.state_dict(), save_path)

            print("Saved best model!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=32, type=int)
    args = parser.parse_args()
    train_and_val(args.batch_size)
