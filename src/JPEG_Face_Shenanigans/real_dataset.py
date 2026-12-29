from datasets import load_dataset, Split
import torch
from torchvision import transforms
import matplotlib.pyplot


class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self, set) -> None:
        super().__init__()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.D_train = load_dataset(
                "eurecom-ds/celeba_hq_mask",
                split=Split.TRAIN
            )

        self.D_val = load_dataset(
                "eurecom-ds/celeba_hq_mask",
                split=Split.VALIDATION
            )
        
        self.D_test = load_dataset(
                "eurecom-ds/celeba_hq_mask",
                split=Split.TEST
            )

        self.set = set


    def __len__(self):
        if self.set == "train":
            length = len(self.D_train)
        
        elif self.set == "val":
            length = len(self.D_val)

        else:
            length = len(self.D_test)

        return length

    def __getitem__(self, index):
        if self.set == "train":
            img = self.D_train[index]["image"].convert("RGB")
        
        elif self.set == "val":
            img = self.D_val[index]["image"].convert("RGB")

        else:
            img = self.D_test[index]["image"].convert("RGB")

        return self.t(img), 1

if __name__ == "__main__":
    d = RealImageDataset("train")
    img = d[1][0]

    out = img.permute(1, 2, 0)
    matplotlib.pyplot.imshow(out)
    matplotlib.pyplot.axis("off")
    matplotlib.pyplot.show()