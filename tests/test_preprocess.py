"""
Unit tests for data preprocessing functions
"""
import pytest
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocess import (
    preprocess_image,
    get_transforms,
    CatsDogsDataset
)


class TestPreprocessing:
    """Test suite for preprocessing functions"""
    
    def test_preprocess_image_rgb(self, tmp_path):
        """Test preprocessing of RGB image"""
        # Create a test image
        test_image = Image.new('RGB', (500, 500), color='red')
        image_path = tmp_path / "test.jpg"
        test_image.save(image_path)
        
        # Preprocess
        processed = preprocess_image(str(image_path), target_size=(224, 224))
        
        assert processed is not None
        assert processed.size == (224, 224)
        assert processed.mode == 'RGB'
    
    def test_preprocess_image_grayscale(self, tmp_path):
        """Test preprocessing converts grayscale to RGB"""
        # Create a grayscale test image
        test_image = Image.new('L', (500, 500), color=128)
        image_path = tmp_path / "test_gray.jpg"
        test_image.save(image_path)
        
        # Preprocess
        processed = preprocess_image(str(image_path), target_size=(224, 224))
        
        assert processed is not None
        assert processed.size == (224, 224)
        assert processed.mode == 'RGB'
    
    def test_preprocess_image_different_sizes(self):
        """Test preprocessing with different target sizes"""
        test_image = Image.new('RGB', (1000, 800), color='blue')
        
        # Save temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            test_image.save(f.name)
            
            # Test different sizes
            for size in [(128, 128), (224, 224), (512, 512)]:
                processed = preprocess_image(f.name, target_size=size)
                assert processed.size == size
    
    def test_preprocess_invalid_image(self):
        """Test preprocessing with invalid image path"""
        processed = preprocess_image("nonexistent.jpg")
        assert processed is None
    
    def test_get_transforms_training(self):
        """Test training transforms (with augmentation)"""
        transform = get_transforms(augment=True)
        
        # Create test image
        test_image = Image.new('RGB', (224, 224), color='green')
        
        # Apply transform
        transformed = transform(test_image)
        
        assert isinstance(transformed, torch.Tensor)
        assert transformed.shape == (3, 224, 224)
        assert transformed.dtype == torch.float32
    
    def test_get_transforms_validation(self):
        """Test validation transforms (no augmentation)"""
        transform = get_transforms(augment=False)
        
        # Create test image
        test_image = Image.new('RGB', (224, 224), color='yellow')
        
        # Apply transform
        transformed = transform(test_image)
        
        assert isinstance(transformed, torch.Tensor)
        assert transformed.shape == (3, 224, 224)
        assert transformed.dtype == torch.float32
    
    def test_transform_normalization(self):
        """Test that transforms normalize the image properly"""
        transform = get_transforms(augment=False)
        
        # Create white image
        test_image = Image.new('RGB', (224, 224), color='white')
        
        # Apply transform
        transformed = transform(test_image)
        
        # Check that values are normalized (not in 0-255 range)
        assert transformed.min() < 0 or transformed.max() < 2
    
    def test_cats_dogs_dataset_initialization(self, tmp_path):
        """Test CatsDogsDataset initialization"""
        # Create mock directory structure
        cats_dir = tmp_path / "cats"
        dogs_dir = tmp_path / "dogs"
        cats_dir.mkdir()
        dogs_dir.mkdir()
        
        # Create mock images
        for i in range(5):
            img = Image.new('RGB', (224, 224))
            img.save(cats_dir / f"cat_{i}.jpg")
            img.save(dogs_dir / f"dog_{i}.jpg")
        
        # Create dataset
        dataset = CatsDogsDataset(str(tmp_path))
        
        assert len(dataset) == 10  # 5 cats + 5 dogs
    
    def test_cats_dogs_dataset_getitem(self, tmp_path):
        """Test CatsDogsDataset __getitem__ method"""
        # Create mock directory structure
        cats_dir = tmp_path / "cats"
        cats_dir.mkdir()
        
        # Create mock image
        img = Image.new('RGB', (224, 224), color='red')
        img.save(cats_dir / "cat_0.jpg")
        
        # Create dataset with transform
        transform = get_transforms(augment=False)
        dataset = CatsDogsDataset(str(tmp_path), transform=transform)
        
        # Get item
        image, label = dataset[0]
        
        assert isinstance(image, torch.Tensor)
        assert image.shape == (3, 224, 224)
        assert label == 0  # Cat label
    
    def test_dataset_labels(self, tmp_path):
        """Test that dataset assigns correct labels"""
        # Create mock directory structure
        cats_dir = tmp_path / "cats"
        dogs_dir = tmp_path / "dogs"
        cats_dir.mkdir()
        dogs_dir.mkdir()
        
        # Create mock images
        img = Image.new('RGB', (224, 224))
        img.save(cats_dir / "cat_0.jpg")
        img.save(dogs_dir / "dog_0.jpg")
        
        # Create dataset
        dataset = CatsDogsDataset(str(tmp_path))
        
        # Check labels
        _, cat_label = dataset[0]
        _, dog_label = dataset[1]
        
        assert cat_label == 0
        assert dog_label == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
