import torch
from torch.utils.data import random_split, ConcatDataset
from src.real_dataset import RealImageDataset
from src.fake_dataset import FakeImageDataset


real_full = RealImageDataset()
fake_full = FakeImageDataset(len = len(real_full))


def split_dataset(dataset):
    n = len(dataset)

    train_size = int(0.8 * n)
    val_size = int(0.1 * n)
    test_size = n - train_size - val_size

    return random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )


real_train, real_val, real_test = split_dataset(real_full)
fake_train, fake_val, fake_test = split_dataset(fake_full)

train_dataset = ConcatDataset([
    real_train,
    fake_train
])

val_dataset = ConcatDataset([
    real_val,
    fake_val
])

test_dataset = ConcatDataset([
    real_test,
    fake_test
])