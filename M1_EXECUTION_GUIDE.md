# M1: Model Development & Experiment Tracking - Execution Guide

This guide will help you complete M1 step by step.

## Prerequisites Setup

### 1. Set up Kaggle API Credentials

```bash
# Create .kaggle directory
mkdir -p ~/.kaggle

# Download kaggle.json from: https://www.kaggle.com/settings
# Click "Create New API Token" button
# This downloads kaggle.json file

# Upload kaggle.json to your VM and move it:
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 2. Install Dependencies

```bash
# Navigate to project directory
cd /path/to/cats-dogs-mlops

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt
```

## Step 1: Initialize Git Repository

```bash
# Initialize git (if not already done)
git init

# Add remote (replace with your repo URL)
git remote add origin <your-github-repo-url>

# Create .gitignore (already exists)
# Add and commit initial structure
git add .
git commit -m "Initial project structure"
```

## Step 2: Download Dataset from Kaggle

```bash
# Run the download script
python src/data/download_data.py
```

**Expected Output:**
- Dataset will be downloaded to `data/raw/`
- You should see train and test folders
- Training folder should have ~25,000 images (cat.*.jpg and dog.*.jpg)

**Verify:**
```bash
ls -l data/raw/train/ | head -20
# Should show cat.0.jpg, cat.1.jpg, ..., dog.0.jpg, dog.1.jpg, ...
```

## Step 3: Initialize DVC for Data Versioning

```bash
# Initialize DVC
dvc init

# Add data to DVC tracking
dvc add data/raw

# This creates data/raw.dvc file
# Commit to git
git add data/raw.dvc data/.gitignore .dvc/
git commit -m "Add raw data to DVC tracking"
```

**What this does:**
- DVC tracks your data files
- Git only tracks metadata (*.dvc files)
- Large data files are not committed to git

## Step 4: Preprocess Data

```bash
# Run preprocessing script
python src/data/preprocess.py
```

**Expected Output:**
- Images will be resized to 224x224
- Data will be split into train/val/test (80%/10%/10%)
- Organized into: `data/processed/{train,val,test}/{cats,dogs}/`

**Verify:**
```bash
# Count images in each split
echo "Train cats:" && ls data/processed/train/cats/ | wc -l
echo "Train dogs:" && ls data/processed/train/dogs/ | wc -l
echo "Val cats:" && ls data/processed/val/cats/ | wc -l
echo "Val dogs:" && ls data/processed/val/dogs/ | wc -l
echo "Test cats:" && ls data/processed/test/cats/ | wc -l
echo "Test dogs:" && ls data/processed/test/dogs/ | wc -l
```

**Add processed data to DVC:**
```bash
dvc add data/processed
git add data/processed.dvc
git commit -m "Add processed data to DVC"
```

## Step 5: Test Model Architecture

```bash
# Test the model to ensure it works
python src/models/model.py
```

**Expected Output:**
- Model architecture printed
- Total parameters count
- Test forward pass successful

## Step 6: Train Model with MLflow Tracking

```bash
# Start MLflow UI in a separate terminal (optional - for viewing in browser)
mlflow ui --port 5000

# In your main terminal, run training
python src/models/train.py --model SimpleCNN
```

**Expected Behavior:**
- Training will run for up to 10 epochs (or until early stopping)
- Each epoch shows train/val loss and accuracy
- Best model saved to `models/best_model.pth`
- MLflow logs all metrics, parameters, and artifacts

**Monitor Training:**
- Open browser: `http://<your-vm-ip>:5000`
- View experiment runs, metrics, confusion matrix

## Step 7: Verify MLflow Tracking

```bash
# Check MLflow runs directory
ls -l mlruns/

# View run details
mlflow ui --port 5000
```

**What to verify:**
- Experiment name: "cats-dogs-classification"
- Logged parameters: epochs, batch_size, learning_rate, etc.
- Logged metrics: train_loss, val_loss, accuracies, etc.
- Artifacts: model, confusion_matrix.png

## Step 8: Commit Everything to Git

```bash
# Add all changes
git add .

# Commit
git commit -m "Complete M1: Model development and experiment tracking"

# Push to remote
git push origin main
```

## Troubleshooting

### Issue: CUDA Out of Memory
**Solution:** Reduce batch_size in `configs/config.yaml`
```yaml
data:
  batch_size: 16  # or even 8
```

### Issue: Kaggle API Error
**Solution:** 
```bash
# Ensure kaggle.json has correct permissions
chmod 600 ~/.kaggle/kaggle.json

# Test kaggle CLI
kaggle datasets list
```

### Issue: MLflow UI not accessible
**Solution:**
```bash
# If on cloud VM, use SSH tunnel
ssh -L 5000:localhost:5000 user@your-vm-ip

# Then access http://localhost:5000 on your local machine
```

## M1 Checklist

- [ ] Git initialized and remote added
- [ ] DVC initialized
- [ ] Kaggle dataset downloaded to `data/raw/`
- [ ] Raw data tracked with DVC (`data/raw.dvc`)
- [ ] Data preprocessed to `data/processed/`
- [ ] Processed data tracked with DVC (`data/processed.dvc`)
- [ ] SimpleCNN model architecture implemented
- [ ] Training script with MLflow tracking implemented
- [ ] Model trained successfully
- [ ] MLflow experiment logged with metrics and artifacts
- [ ] Best model saved to `models/best_model.pth`
- [ ] All code committed to Git

## Expected Deliverables for M1

1. **Git Repository** with:
   - Source code for data processing, model, and training
   - Configuration files
   - .gitignore properly configured

2. **DVC Tracking**:
   - `data/raw.dvc` file
   - `data/processed.dvc` file

3. **Trained Model**:
   - `models/best_model.pth`

4. **MLflow Artifacts**:
   - Experiment with logged runs
   - Parameters, metrics, and confusion matrix

## Next Steps

After completing M1, you're ready for:
- **M2:** Build FastAPI inference service and Dockerfile
- **M3:** Set up CI pipeline with GitHub Actions
- **M4:** Deploy to Kubernetes/Docker Compose
- **M5:** Add monitoring and logging
