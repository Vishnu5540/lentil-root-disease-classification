import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


CLASS_TO_ID = {
    "Resistant": 0,
    "Partially Resistant": 1,
    "Susceptible": 2,
}


def resize_with_padding(image, size=224):
    image = ImageOps.contain(
        image,
        (size, size),
        method=Image.Resampling.BICUBIC
    )

    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image, (x, y))

    return canvas


class LentilRootDataset(Dataset):
    def __init__(self, manifest_path, split, image_size=224, augment=False):
        self.manifest_path = Path(manifest_path)
        self.project_root = self.manifest_path.resolve().parents[3]

        with self.manifest_path.open(
            newline="", encoding="utf-8"
        ) as f:
            rows = list(csv.DictReader(f))

        self.rows = [
            row for row in rows
            if row["split"] == split
        ]

        if not self.rows:
            raise ValueError(f"No images found for split: {split}")

        self.split = split
        self.image_size = image_size
        self.augment = augment

        self.augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10,
                saturation=0.05
            ),
        ])

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = self.project_root / row["Image_Path"]

        with Image.open(image_path) as img:
            image = resize_with_padding(
                img.convert("RGB"),
                self.image_size
            )

        if self.augment:
            image = self.augmentation(image)

        image = self.to_tensor(image)
        label = CLASS_TO_ID[row["class_name"]]

        return image, torch.tensor(label, dtype=torch.long)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(config):
    manifest = config["manifest"]
    size = config["image_size"]
    batch_size = config["batch_size"]
    workers = config["num_workers"]

    datasets = {
        "train": LentilRootDataset(
            manifest, "train", size, augment=True
        ),
        "validation": LentilRootDataset(
            manifest, "validation", size, augment=False
        ),
        "test": LentilRootDataset(
            manifest, "test", size, augment=False
        ),
    }

    generator = torch.Generator()
    generator.manual_seed(config["random_seed"])

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=workers > 0
        ),
        "validation": DataLoader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0
        ),
    }

    return loaders
