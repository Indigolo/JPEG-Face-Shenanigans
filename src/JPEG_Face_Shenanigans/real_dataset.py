from datasets import load_dataset, Split
import torch
from torchvision import transforms
import matplotlib.pyplot


class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self, set) -> None:
        super().__init__()

        self.t = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        if set == "train":
            self.D = load_dataset(
                    "eurecom-ds/celeba_hq_mask",
                    split=Split.TRAIN
                )

        elif set == "val":
            self.D = load_dataset(
                    "eurecom-ds/celeba_hq_mask",
                    split=Split.VALIDATION
                )

        else:
            self.D = load_dataset(
                    "eurecom-ds/celeba_hq_mask",
                    split=Split.TEST
                )


    def __len__(self):
        return len(self.D)

    def __getitem__(self, index):
        img = self.D[index]["image"].convert("RGB")

        return self.t(img), 1

if __name__ == "__main__":
    d = RealImageDataset("train")
    img = d[1][0]

    out = img.permute(1, 2, 0)
    matplotlib.pyplot.imshow(out)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.show()