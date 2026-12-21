import torch
import matplotlib.pyplot
from torchvision.datasets import CelebA
from torchvision import transforms
from pathlib import Path

DATASET_LENGTH = 42


class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        super().__init__()

        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        self.D = CelebA(
            root="./data",
            split="train", # Maybe change to "all"?
            transform=transform,
            download=False
        )

    def __len__(self):
        return DATASET_LENGTH

    def __getitem__(self, index):
        seed = index + 6510
        img, _ = self.D[seed]
        return img

if __name__ == "__main__":
    d = RealImageDataset()
    img = d[1]

    out = img.permute(1, 2, 0)
    matplotlib.pyplot.imshow(out)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.show()