"""
Download Cats vs Dogs dataset from Kaggle
"""
import os
import sys
import zipfile
from pathlib import Path
import shutil

def download_kaggle_dataset():
    """Download and extract Cats vs Dogs dataset from Kaggle"""
    
    # Check if kaggle.json exists
    kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
    if not kaggle_json.exists():
        print("Error: Kaggle API credentials not found!")
        print("Please download kaggle.json from https://www.kaggle.com/settings")
        print(f"and place it in {kaggle_json.parent}")
        sys.exit(1)
    
    # Create data directories
    data_dir = Path("data")
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading Cats vs Dogs dataset from Kaggle...")
    
    # Import kaggle after checking credentials
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Error: kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    # Download dataset
    dataset_name = "salader/dogs-vs-cats"
    
    try:
        print(f"Downloading {dataset_name}...")
        api.dataset_download_files(dataset_name, path=raw_dir, unzip=True)
        print(f"Dataset downloaded to {raw_dir}")
        
        # Check downloaded files
        print("\nDownloaded files:")
        for file in raw_dir.rglob('*'):
            if file.is_file():
                print(f"  {file.relative_to(data_dir)}")
        
        # The dataset usually comes in a specific structure
        # Let's organize it properly
        organize_dataset(raw_dir)
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nAlternative: Download manually from:")
        print("https://www.kaggle.com/datasets/salader/dogs-vs-cats")
        sys.exit(1)

def organize_dataset(raw_dir):
    """Organize downloaded dataset into train/test folders"""
    print("\nOrganizing dataset...")
    
    # Find the train and test zip files or folders
    train_dir = raw_dir / "train"
    test_dir = raw_dir / "test"
    
    # Check if we need to extract any zip files
    for zip_file in raw_dir.glob("*.zip"):
        print(f"Extracting {zip_file.name}...")
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        # Optionally remove the zip file
        # zip_file.unlink()
    
    # Count images
    if train_dir.exists():
        train_images = list(train_dir.glob("*.jpg")) + list(train_dir.glob("*.png"))
        print(f"Found {len(train_images)} training images")
    
    if test_dir.exists():
        test_images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
        print(f"Found {len(test_images)} test images")
    
    print("\nDataset organization complete!")
    print(f"Raw data location: {raw_dir.absolute()}")

if __name__ == "__main__":
    download_kaggle_dataset()
