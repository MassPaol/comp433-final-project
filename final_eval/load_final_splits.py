"""Load the fixed binary CIFAR-10 tasks for COMP 433 final evaluation."""
from pathlib import Path
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10


class TwoClassSubset(Dataset):
    def __init__(self, dataset, indices, classes):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.label_map = {int(label): i for i, label in enumerate(classes)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[int(self.indices[index])]
        return image, self.label_map[int(label)]


def load_split(instance, train_transform, test_transform, data_root="./data", download=True):
    """Return (train_set, test_set, metadata) for an instance numbered 1..50.

    The training subset has 50 examples per class. The test subset contains
    every official test example from the same two classes. Both use labels 0/1.
    Use test_transform without random augmentation.
    """
    if isinstance(instance, bool) or not isinstance(instance, int) or not 1 <= instance <= 50:
        raise ValueError("instance must be an integer from 1 to 50")
    path = Path(__file__).resolve().parent / "splits" / f"split-{instance:02d}.json"
    metadata = json.loads(path.read_text())
    train_data = CIFAR10(data_root, train=True, transform=train_transform, download=download)
    test_data = CIFAR10(data_root, train=False, transform=test_transform, download=download)
    classes = metadata["classes_original"]
    train_set = TwoClassSubset(train_data, metadata["train_indices"], classes)
    test_set = TwoClassSubset(test_data, metadata["test_indices"], classes)
    assert len(train_set) == 100 and len(test_set) == 2000
    return train_set, test_set, metadata


def make_loaders(instance, train_transform, test_transform, data_root="./data",
                 batch_size=32, download=True):
    """Convenience wrapper compatible with the project's train/test loops."""
    import torch
    train_set, test_set, metadata = load_split(instance, train_transform, test_transform,
                                              data_root, download)
    generator = torch.Generator().manual_seed(metadata["seed"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, metadata
