from .train_and_val import init_model, test_loader
from src.splits import test_dataset
import torch
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import time

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = init_model().to(device)

    for i in torch.randperm(len(test_dataset))[:10].tolist():
        start = time.perf_counter()
        test_dataset[i]
        print(i, f"{time.perf_counter() - start:.3f}s")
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

        if len(labels) == 3:
            break

    outputs = torch.cat(outputs) # n, 2
    labels = torch.cat(labels) # n

    probs = torch.softmax(outputs.float(), dim=1)[:, 1]
    print(probs, labels)
    roc_auc = roc_auc_score(labels.numpy(), probs.numpy())

    return roc_auc

if __name__ == "__main__":
    main()