from datasets import load_dataset, Split
import torch
from torchvision import transforms
import matplotlib.pyplot


class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        super().__init__()

        self.t = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.5, 0.5, 0.5],
                        std=[0.5, 0.5, 0.5]
                    )
                ])

        self.D = load_dataset(
                "mattymchen/celeba-hq",
                split=Split.ALL # Usually use "all", as the splits are not canonical
            )


    def __len__(self):
        return len(self.D)

    def __getitem__(self, index):
        img = self.D[index]["image"].convert("RGB")
        return self.t(img), 1

if __name__ == "__main__":
    d = RealImageDataset()
    img = d[1][0]

    out = img.permute(1, 2, 0)
    matplotlib.pyplot.imshow(out)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.show()