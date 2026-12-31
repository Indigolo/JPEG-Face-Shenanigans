import argparse

from torch.utils.data import DataLoader

from src.JPEG_Face_Shenanigans.jpeg_augmentation_dataset import JpegAugmentationDataset
from .train_and_val import init_model
from .splits import test_dataset
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score


def test(checkpoint_path, batch_size, comp_levels=[-1, 100, 90, 70, 50, 30]):
    test_dataset(
        checkpoint_path=checkpoint_path, dataset=test_dataset, batch_size=batch_size
    )

    comp_levels = comp_levels
    print(f"Testing with JPEG compression levels {comp_levels}")
    for comp in comp_levels:
        if comp == -1:
            print("Current compression: Uncompressed")
        else:
            print(f"Current compression: {comp}")
        test_dataset(
            checkpoint_path=checkpoint_path,
            dataset=JpegAugmentationDataset(test_dataset, comp_levels=[comp]),
            batch_size=batch_size,
        )


@torch.no_grad()
def test_dataset(checkpoint_path, dataset, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_model().to(device)
    checkpoint = torch.load(checkpoint_path, weights_only=False)

    model.load_state_dict(checkpoint)

    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()

    outputs = []
    labels = []

    for images, batch_labels in tqdm(test_loader):
        images = images.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True).long()

        batch_outputs = model(images)
        outputs.append(batch_outputs)
        labels.append(batch_labels)

    outputs = torch.cat(outputs)  # n, 2
    labels = torch.cat(labels)  # n

    probs = torch.softmax(outputs.float(), dim=1)[:, 1]
    roc_auc = roc_auc_score(labels.cpu().numpy(), probs.cpu().numpy())

    print(f"ROC-AUC: {roc_auc:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--batch_size")
    args = parser.parse_args()
    test(checkpoint_path=args.checkpoint, batch_size=args.batch_size)
