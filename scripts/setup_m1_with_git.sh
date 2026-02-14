#!/bin/bash

# M1 Setup Script with Git & GitHub Integration
# This script automates the M1 module setup

set -e  # Exit on error

echo "========================================="
echo "M1: Model Development & Experiment Tracking"
echo "With Git & GitHub Integration"
echo "========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if in project directory
if [ ! -f "requirements.txt" ]; then
    print_error "requirements.txt not found. Are you in the project directory?"
    exit 1
fi

# Step 0: Git Configuration
print_step "Checking Git configuration..."
if ! git config user.name > /dev/null 2>&1; then
    print_warning "Git user.name not configured"
    read -p "Enter your name for Git commits: " git_name
    git config --global user.name "$git_name"
fi

if ! git config user.email > /dev/null 2>&1; then
    print_warning "Git user.email not configured"
    read -p "Enter your email for Git commits: " git_email
    git config --global user.email "$git_email"
fi

print_success "Git configured: $(git config user.name) <$(git config user.email)>"

# Step 1: Initialize Git
print_step "Initializing Git repository..."
if [ ! -d ".git" ]; then
    git init
    print_success "Git initialized"
    
    # Ask for remote repository
    echo ""
    print_warning "Have you created a GitHub repository? (y/n)"
    read -p "Answer: " has_repo
    
    if [ "$has_repo" == "y" ] || [ "$has_repo" == "Y" ]; then
        read -p "Enter your GitHub repository URL (e.g., https://github.com/username/cats-dogs-mlops.git): " repo_url
        git remote add origin "$repo_url"
        print_success "Remote repository added: $repo_url"
    else
        print_warning "Skipping remote repository setup"
        print_warning "You can add it later with: git remote add origin <url>"
    fi
else
    print_success "Git already initialized"
fi

# Step 2: Check Kaggle credentials
print_step "Checking Kaggle credentials..."
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    print_error "Kaggle credentials not found!"
    echo ""
    echo "Please follow these steps:"
    echo "1. Go to https://www.kaggle.com/settings"
    echo "2. Scroll to 'API' section"
    echo "3. Click 'Create New API Token'"
    echo "4. Download kaggle.json"
    echo "5. Upload to your VM and run:"
    echo "   mkdir -p ~/.kaggle"
    echo "   mv kaggle.json ~/.kaggle/"
    echo "   chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    exit 1
fi
chmod 600 "$HOME/.kaggle/kaggle.json"  # Ensure correct permissions
print_success "Kaggle credentials found"

# Step 3: Initialize DVC
print_step "Initializing DVC..."
if [ ! -d ".dvc" ]; then
    dvc init
    git add .dvc .dvcignore
    git commit -m "Initialize DVC" || print_warning "Nothing to commit"
    print_success "DVC initialized"
else
    print_success "DVC already initialized"
fi

# Step 4: Create .gitignore if needed
print_step "Setting up .gitignore..."
if [ ! -f ".gitignore" ]; then
    cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*.so
venv/
*.egg-info/

# Data
/data/raw
/data/processed

# Models
models/*.pth
models/*.pt

# Logs
logs/
*.log

# MLflow
mlruns/
mlartifacts/

# IDE
.vscode/
.idea/
.DS_Store
EOF
    git add .gitignore
    git commit -m "Add .gitignore" || print_warning "Nothing to commit"
    print_success ".gitignore created"
else
    print_success ".gitignore already exists"
fi

# Step 5: Initial commit of code
print_step "Committing initial code..."
git add .
git commit -m "Initial commit: MLOps project structure for M1" || print_success "No changes to commit"

# Step 6: Download dataset
print_step "Downloading dataset from Kaggle..."
if [ ! -d "data/raw/train" ]; then
    python src/data/download_data.py
    print_success "Dataset downloaded"
else
    print_success "Dataset already downloaded"
fi

# Step 7: Track raw data with DVC
print_step "Tracking raw data with DVC..."
if [ ! -f "data/raw.dvc" ]; then
    dvc add data/raw
    git add data/raw.dvc data/.gitignore
    git commit -m "Track raw data with DVC"
    print_success "Raw data tracked with DVC"
else
    print_success "Raw data already tracked"
fi

# Step 8: Preprocess data
print_step "Preprocessing data..."
if [ ! -d "data/processed/train" ]; then
    python src/data/preprocess.py
    print_success "Data preprocessed"
else
    print_success "Data already preprocessed"
fi

# Step 9: Track processed data with DVC
print_step "Tracking processed data with DVC..."
if [ ! -f "data/processed.dvc" ]; then
    dvc add data/processed
    git add data/processed.dvc
    git commit -m "Track processed data with DVC"
    print_success "Processed data tracked with DVC"
else
    print_success "Processed data already tracked"
fi

# Step 10: Test model
print_step "Testing model architecture..."
python src/models/model.py > /dev/null 2>&1
print_success "Model architecture verified"

# Step 11: Final commit
print_step "Final commit..."
git add .
git commit -m "Complete M1 setup - ready for training" || print_success "No changes to commit"

# Step 12: Push to GitHub (if remote exists)
if git remote | grep -q origin; then
    print_step "Pushing to GitHub..."
    echo ""
    print_warning "You will be prompted for GitHub credentials"
    echo "Username: Your GitHub username"
    echo "Password: Your Personal Access Token (NOT your GitHub password)"
    echo ""
    read -p "Push to GitHub now? (y/n): " push_now
    
    if [ "$push_now" == "y" ] || [ "$push_now" == "Y" ]; then
        git push -u origin main || git push -u origin master || print_warning "Push failed - you can push manually later with: git push -u origin main"
        print_success "Code pushed to GitHub"
    else
        print_warning "Skipped GitHub push. You can push later with: git push -u origin main"
    fi
fi

echo ""
echo "========================================="
echo -e "${GREEN}M1 Setup Complete!${NC}"
echo "========================================="
echo ""
echo "Git Repository Status:"
git status
echo ""
echo "Next steps:"
echo "1. Start MLflow UI (optional - in separate terminal):"
echo "   mlflow ui --port 5000"
echo ""
echo "2. Train the model:"
echo "   python src/models/train.py --model SimpleCNN"
echo ""
echo "3. View training progress in MLflow UI:"
echo "   http://localhost:5000 (or your-vm-ip:5000)"
echo ""
echo "4. After training, commit and push your model:"
echo "   git add ."
echo "   git commit -m 'Add trained model and results'"
echo "   git push"
echo ""
