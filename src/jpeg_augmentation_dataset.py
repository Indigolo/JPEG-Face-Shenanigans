import torch.utils.data
from torch.utils.data import ConcatDataset

from src.fake_dataset import FakeImageDataset
from src.real_dataset import RealImageDataset

# Sets already combined here
from src.splits import train_dataset, val_dataset, test_dataset


class JpegAugmentationDataset(torch.utils.data.Dataset):
    def __init__(self):
        real_image_dataset = RealImageDataset()
        fake_image_dataset = FakeImageDataset()
        self.combined_dataset = ConcatDataset([real_image_dataset, fake_image_dataset])

    def __len__(self):
        return len(self.combined_dataset)

    def __getitem__(self, item):
        return self.combined_dataset[item]