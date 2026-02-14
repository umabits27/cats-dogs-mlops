"""
Data preprocessing utilities for Cats vs Dogs classification
"""
import os
import shutil
from pathlib import Path
from typing import Tuple, List
import yaml

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def preprocess_image(image_path: str, target_size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """
    Preprocess a single image
    
    Args:
        image_path: Path to image file
        target_size: Target size for resizing (height, width)
    
    Returns:
        Preprocessed PIL Image
    """
    try:
        # Open image
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        return img
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def organize_data(raw_dir: str, processed_dir: str, config: dict):
    """
    Organize raw data into train/val/test splits
    
    Args:
        raw_dir: Directory containing raw data
        processed_dir: Directory to save processed data
        config: Configuration dictionary
    """
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    
    # Create processed directory structure
    for split in ['train', 'val', 'test']:
        for class_name in ['cats', 'dogs']:
            (processed_path / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Find all images in train directory
    train_dir = raw_path / "train"
    if not train_dir.exists():
        print(f"Error: {train_dir} does not exist!")
        return
    
    # Get all image files
    cat_images = sorted(list(train_dir.glob("cat.*.jpg")))
    dog_images = sorted(list(train_dir.glob("dog.*.jpg")))
    
    print(f"Found {len(cat_images)} cat images")
    print(f"Found {len(dog_images)} dog images")
    
    # Split data
    train_split = config['data']['train_split']
    val_split = config['data']['val_split']
    
    # Process cats
    process_and_split_images(
        cat_images, 
        processed_path, 
        'cats',
        train_split,
        val_split,
        config['data']['image_size']
    )
    
    # Process dogs
    process_and_split_images(
        dog_images,
        processed_path,
        'dogs',
        train_split,
        val_split,
        config['data']['image_size']
    )
    
    # Print summary
    print("\nData organization complete!")
    for split in ['train', 'val', 'test']:
        for class_name in ['cats', 'dogs']:
            split_dir = processed_path / split / class_name
            count = len(list(split_dir.glob("*.jpg")))
            print(f"{split}/{class_name}: {count} images")


def process_and_split_images(
    image_paths: List[Path],
    processed_dir: Path,
    class_name: str,
    train_split: float,
    val_split: float,
    image_size: List[int]
):
    """Process and split images into train/val/test"""
    
    # Calculate splits
    n_total = len(image_paths)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    
    # Split indices
    train_imgs = image_paths[:n_train]
    val_imgs = image_paths[n_train:n_train + n_val]
    test_imgs = image_paths[n_train + n_val:]
    
    # Process and save
    for split_name, split_imgs in [('train', train_imgs), ('val', val_imgs), ('test', test_imgs)]:
        for img_path in split_imgs:
            # Preprocess
            img = preprocess_image(str(img_path), tuple(image_size))
            
            if img is not None:
                # Save to processed directory
                save_path = processed_dir / split_name / class_name / img_path.name
                img.save(save_path, 'JPEG', quality=95)


class CatsDogsDataset(Dataset):
    """Custom Dataset for Cats vs Dogs"""
    
    def __init__(self, root_dir: str, transform=None):
        """
        Args:
            root_dir: Directory with cat and dog subdirectories
            transform: Optional transform to be applied on images
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Get all image paths and labels
        self.image_paths = []
        self.labels = []
        
        # Cats (label 0)
        cat_dir = self.root_dir / 'cats'
        if cat_dir.exists():
            for img_path in cat_dir.glob('*.jpg'):
                self.image_paths.append(img_path)
                self.labels.append(0)
        
        # Dogs (label 1)
        dog_dir = self.root_dir / 'dogs'
        if dog_dir.exists():
            for img_path in dog_dir.glob('*.jpg'):
                self.image_paths.append(img_path)
                self.labels.append(1)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(augment: bool = True):
    """Get image transformations"""
    
    if augment:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/Test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    return transform


def get_dataloaders(config: dict):
    """Create train, validation, and test dataloaders"""
    
    processed_dir = config['data']['processed_dir']
    batch_size = config['data']['batch_size']
    num_workers = config['data']['num_workers']
    
    # Create datasets
    train_dataset = CatsDogsDataset(
        root_dir=f"{processed_dir}/train",
        transform=get_transforms(augment=True)
    )
    
    val_dataset = CatsDogsDataset(
        root_dir=f"{processed_dir}/val",
        transform=get_transforms(augment=False)
    )
    
    test_dataset = CatsDogsDataset(
        root_dir=f"{processed_dir}/test",
        transform=get_transforms(augment=False)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Load config
    config = load_config()
    
    # Organize and preprocess data
    raw_dir = config['data']['raw_dir']
    processed_dir = config['data']['processed_dir']
    
    print("Starting data preprocessing...")
    organize_data(raw_dir, processed_dir, config)
    
    print("\nPreprocessing complete!")
    print(f"Processed data saved to: {processed_dir}")
