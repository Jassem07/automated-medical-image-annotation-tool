"""
Dataset Downloader for Medical Image Classification
Downloads and prepares popular medical image datasets

This script helps download common medical image datasets for training
"""

import os
import requests
import zipfile
from pathlib import Path
import kaggle

def download_chest_xray_dataset():
    """
    Download Chest X-Ray Images (Pneumonia) dataset from Kaggle
    
    Note: Requires Kaggle API setup
    """
    print("Downloading Chest X-Ray dataset from Kaggle...")
    
    try:
        # Download using Kaggle API
        kaggle.api.dataset_download_files(
            'paultimothymooney/chest-xray-pneumonia',
            path='.',
            unzip=True
        )
        
        # Rename folder to 'dataset'
        if os.path.exists('chest-xray-pneumonia'):
            if os.path.exists('dataset'):
                import shutil
                shutil.rmtree('dataset')
            os.rename('chest-xray-pneumonia', 'dataset')
        
        print("Dataset downloaded successfully!")
        print("Dataset structure:")
        print("dataset/")
        print("  ├── train/")
        print("  │   ├── NORMAL/")
        print("  │   └── PNEUMONIA/")
        print("  ├── test/")
        print("  └── val/")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please ensure you have:")
        print("1. Kaggle account and API key setup")
        print("2. Run: pip install kaggle")
        print("3. Place kaggle.json in ~/.kaggle/")

def create_sample_dataset():
    """
    Create a sample dataset structure for testing
    """
    print("Creating sample dataset structure...")
    
    # Create directories
    os.makedirs('dataset/normal', exist_ok=True)
    os.makedirs('dataset/pneumonia', exist_ok=True)
    
    print("Sample dataset structure created:")
    print("dataset/")
    print("  ├── normal/")
    print("  └── pneumonia/")
    print("\nPlease add your medical images to these folders.")

def setup_kaggle_api():
    """
    Instructions for setting up Kaggle API
    """
    print("=== Kaggle API Setup Instructions ===")
    print("1. Create a Kaggle account at https://www.kaggle.com")
    print("2. Go to Account settings and create new API token")
    print("3. Download kaggle.json file")
    print("4. Place kaggle.json in:")
    print("   - Windows: C:\\Users\\<username>\\.kaggle\\kaggle.json")
    print("   - Linux/Mac: ~/.kaggle/kaggle.json")
    print("5. Install kaggle: pip install kaggle")
    print("6. Run this script again")

if __name__ == "__main__":
    print("=== Medical Image Dataset Setup ===")
    print("Choose an option:")
    print("1. Download Chest X-Ray dataset from Kaggle")
    print("2. Create sample dataset structure")
    print("3. Show Kaggle API setup instructions")
    
    choice = input("Enter your choice (1-3): ")
    
    if choice == "1":
        download_chest_xray_dataset()
    elif choice == "2":
        create_sample_dataset()
    elif choice == "3":
        setup_kaggle_api()
    else:
        print("Invalid choice. Please run the script again.")