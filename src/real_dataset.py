from datasets import load_dataset
import torch
from torchvision import transforms
import matplotlib.pyplot

DATASET_LENGTH = 42


class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self, mode) -> None:
        super().__init__()

        self.t = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        self.D = load_dataset(
                "mattymchen/celeba-hq",
                split=mode
            )


    def __len__(self):
        return DATASET_LENGTH

    def __getitem__(self, index):
        img = self.D[index]["image"].convert("RGB")
        return self.t(img), "real"

if __name__ == "__main__":
    d = RealImageDataset("train")
    img = d[1]

    out = img.permute(1, 2, 0)
    matplotlib.pyplot.imshow(out)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.show()