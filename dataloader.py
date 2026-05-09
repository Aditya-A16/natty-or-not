from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

SPLIT_DIR = Path("./dataset/split")
IMAGE_SIZE = 224
BATCH_SIZE = 32

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def get_dataloaders(split_dir=SPLIT_DIR, batch_size=BATCH_SIZE):
    use_cuda = torch.cuda.is_available()
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
    )

    train_ds = datasets.ImageFolder(split_dir / "train", transform=TRAIN_TRANSFORMS)
    val_ds = datasets.ImageFolder(split_dir / "val", transform=EVAL_TRANSFORMS)
    test_ds = datasets.ImageFolder(split_dir / "test", transform=EVAL_TRANSFORMS)

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()

    print(f"train: {len(train_loader.dataset)} images, {len(train_loader)} batches")
    print(f"val:   {len(val_loader.dataset)} images, {len(val_loader)} batches")
    print(f"test:  {len(test_loader.dataset)} images, {len(test_loader)} batches")
    print(f"classes: {train_loader.dataset.classes}")

    batch = next(iter(train_loader))
    print(f"\nbatch shape: {batch[0].shape}")
    print(f"label shape: {batch[1].shape}")
