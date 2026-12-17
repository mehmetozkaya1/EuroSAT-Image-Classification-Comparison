import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

DATASET_BASE_PATH = "data/EuroSAT_RGB/"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def create_dataloaders(
    dataset_base_path: str,
    img_size: int = 64,
    batch_size: int = 32,
    train_split: float = 0.8,
    mean: list = IMAGENET_MEAN,
    std: list = IMAGENET_STD,
    num_workers: int = 2,
):
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # Same images, two different transforms (augmentation only for training)
    train_full = datasets.ImageFolder(root=dataset_base_path, transform=train_transforms)
    test_full = datasets.ImageFolder(root=dataset_base_path, transform=test_transforms)

    total_size = len(train_full)
    train_size = int(train_split * total_size)
    test_size = total_size - train_size

    # Fixed seed -> identical split every run and for every model
    indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42))
    train_dataset = Subset(train_full, indices[:train_size].tolist())
    test_dataset = Subset(test_full, indices[train_size:].tolist())

    print(f"Total Data: {total_size} | Train: {train_size} | Test: {test_size}")
    print(f"Classes: {train_full.classes}")

    pin = torch.cuda.is_available()
    persistent = num_workers > 0  # avoid re-spawning workers every epoch (slow on Windows)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )

    return train_loader, test_loader, train_full.classes


if __name__ == "__main__":
    train_loader, test_loader, classes = create_dataloaders(
        DATASET_BASE_PATH, img_size=64, batch_size=128)
    images, labels = next(iter(train_loader))
    print(f"Batch: images {tuple(images.shape)}, labels {tuple(labels.shape)}")