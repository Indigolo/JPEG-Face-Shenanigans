import torch
from torch.utils.data import random_split, ConcatDataset, Subset
from .real_dataset import RealImageDataset
from .fake_dataset import FakeImageDataset
from .fake_dataset_diff import FakeDiffImageDataset


real_full_train = RealImageDataset("train")
real_full_val = RealImageDataset("val")
real_full_test = RealImageDataset("test")

n_train = max(1, len(real_full_train) // 10)
indices_train = torch.randperm(
    len(real_full_train),
    generator=torch.Generator().manual_seed(42)
)[:n_train].tolist()

n_val = max(1, len(real_full_val) // 10)
indices_val = torch.randperm(
    len(real_full_val),
    generator=torch.Generator().manual_seed(42)
)[:n_val].tolist()

n_test = max(1, len(real_full_test) // 10)
indices_test = torch.randperm(
    len(real_full_test),
    generator=torch.Generator().manual_seed(42)
)[:n_test].tolist()

real_full_train = Subset(real_full_train, indices_train)
real_full_val = Subset(real_full_val, indices_val)
real_full_test = Subset(real_full_test, indices_test)

fake_full = FakeDiffImageDataset(len = len(real_full_train) + len(real_full_val) + len(real_full_test))

fake_train, fake_val, fake_test = random_split(
        fake_full,
        [len(real_full_train), len(real_full_val), len(real_full_test)],
        generator=torch.Generator().manual_seed(42)
    )

train_dataset = ConcatDataset([
    real_full_train,
    fake_train
])

val_dataset = ConcatDataset([
    real_full_val,
    fake_val
])

test_dataset = ConcatDataset([
    real_full_test,
    fake_test
])