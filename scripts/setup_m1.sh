#!/bin/bash

# M1 Setup Script - Automated execution
# This script automates the M1 module setup

set -e  # Exit on error

echo "========================================="
echo "M1: Model Development & Experiment Tracking"
echo "========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if in project directory
if [ ! -f "requirements.txt" ]; then
    print_error "requirements.txt not found. Are you in the project directory?"
    exit 1
fi

# Step 1: Check Kaggle credentials
print_step "Checking Kaggle credentials..."
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    print_error "Kaggle credentials not found!"
    echo "Please download kaggle.json from https://www.kaggle.com/settings"
    echo "and place it in ~/.kaggle/"
    exit 1
fi
print_success "Kaggle credentials found"

# Step 2: Initialize Git (if not already)
print_step "Initializing Git repository..."
if [ ! -d ".git" ]; then
    git init
    print_success "Git initialized"
else
    print_success "Git already initialized"
fi

# Step 3: Initialize DVC
print_step "Initializing DVC..."
if [ ! -d ".dvc" ]; then
    dvc init
    git add .dvc .dvcignore
    git commit -m "Initialize DVC"
    print_success "DVC initialized"
else
    print_success "DVC already initialized"
fi

# Step 4: Download dataset
print_step "Downloading dataset from Kaggle..."
if [ ! -d "data/raw/train" ]; then
    python src/data/download_data.py
    print_success "Dataset downloaded"
else
    print_success "Dataset already downloaded"
fi

# Step 5: Track raw data with DVC
print_step "Tracking raw data with DVC..."
if [ ! -f "data/raw.dvc" ]; then
    dvc add data/raw
    git add data/raw.dvc data/.gitignore
    git commit -m "Track raw data with DVC"
    print_success "Raw data tracked with DVC"
else
    print_success "Raw data already tracked"
fi

# Step 6: Preprocess data
print_step "Preprocessing data..."
if [ ! -d "data/processed/train" ]; then
    python src/data/preprocess.py
    print_success "Data preprocessed"
else
    print_success "Data already preprocessed"
fi

# Step 7: Track processed data with DVC
print_step "Tracking processed data with DVC..."
if [ ! -f "data/processed.dvc" ]; then
    dvc add data/processed
    git add data/processed.dvc
    git commit -m "Track processed data with DVC"
    print_success "Processed data tracked with DVC"
else
    print_success "Processed data already tracked"
fi

# Step 8: Test model
print_step "Testing model architecture..."
python src/models/model.py > /dev/null 2>&1
print_success "Model architecture verified"

# Step 9: Commit code
print_step "Committing code to Git..."
git add .
git commit -m "Complete M1 setup - ready for training" || print_success "No changes to commit"

echo ""
echo "========================================="
echo -e "${GREEN}M1 Setup Complete!${NC}"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Start MLflow UI (optional):"
echo "   mlflow ui --port 5000"
echo ""
echo "2. Train the model:"
echo "   python src/models/train.py --model SimpleCNN"
echo ""
echo "3. View training progress in MLflow UI:"
echo "   http://localhost:5000 (or your-vm-ip:5000)"
echo ""
