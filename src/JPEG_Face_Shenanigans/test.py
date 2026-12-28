import argparse

from torch.utils.data import DataLoader

from .train_and_val import init_model
from .splits import test_dataset
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

def main(checkpoint_path, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_model().to(device)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )
    model.load_state_dict(checkpoint)
    roc_auc = test(
        model=model,
        loader=test_loader,
        device=device
    )
    print(roc_auc)

@torch.no_grad()
def test(model, loader, device):

    model.eval()

    outputs = []
    labels = []

    for images, batch_labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True).long()

        batch_outputs = model(images)
        outputs.append(batch_outputs)
        labels.append(batch_labels)

    outputs = torch.cat(outputs) # n, 2
    labels = torch.cat(labels) # n

    probs = torch.softmax(outputs.float(), dim=1)[:, 1]
    print(probs, labels)
    roc_auc = roc_auc_score(labels.numpy(), probs.numpy())

    return roc_auc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--batch_size")
    args = parser.parse_args()
    main(checkpoint_path=args.checkpoint, batch_size=args.batch_size)