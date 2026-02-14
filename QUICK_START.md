# 🚀 QUICK START GUIDE - M1 Execution

## What You Have

A complete MLOps project structure with:
- ✅ Data download script
- ✅ Data preprocessing pipeline
- ✅ CNN model architecture (SimpleCNN)  
- ✅ Training script with MLflow tracking
- ✅ DVC configuration
- ✅ All necessary dependencies

## 📋 Prerequisites on Your Cloud VM

1. **Python 3.8+** installed
2. **Git** installed
3. **Kaggle Account** (free) - https://www.kaggle.com

## ⚡ Fastest Way to Get Started

### 1. Get Kaggle API Credentials (2 minutes)

1. Go to https://www.kaggle.com/settings
2. Scroll to "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json`

On your VM:
```bash
mkdir -p ~/.kaggle
# Upload the downloaded kaggle.json to your VM
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 2. Upload Project to Your VM

Upload the entire `cats-dogs-mlops` folder to your cloud VM.

### 3. Install Dependencies (5 minutes)

```bash
cd cats-dogs-mlops

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Automated Setup (10-15 minutes)

```bash
# Run the automated setup script
bash scripts/setup_m1.sh
```

This script will:
- ✅ Initialize Git
- ✅ Initialize DVC
- ✅ Download Cats vs Dogs dataset (~500MB)
- ✅ Preprocess images (resize to 224x224)
- ✅ Track data with DVC
- ✅ Verify model architecture

### 5. Train the Model (20-30 minutes depending on hardware)

```bash
# Option A: Train with default settings
python src/models/train.py --model SimpleCNN

# Option B: Use ResNet18 (faster, better accuracy)
python src/models/train.py --model ResNet18
```

### 6. View Results in MLflow

```bash
# Start MLflow UI
mlflow ui --port 5000
```

If on cloud VM, access via: `http://YOUR_VM_IP:5000`

Or use SSH tunneling from your local machine:
```bash
ssh -L 5000:localhost:5000 user@your-vm-ip
# Then open http://localhost:5000 in your browser
```

## 📊 What Training Does

1. Loads 25,000 images (cats and dogs)
2. Splits: 80% train, 10% validation, 10% test
3. Trains CNN for up to 10 epochs
4. Logs everything to MLflow:
   - Parameters (learning rate, batch size, etc.)
   - Metrics (loss, accuracy, precision, recall, F1)
   - Artifacts (model, confusion matrix)
5. Saves best model to `models/best_model.pth`

## ✅ M1 Completion Checklist

After running everything, you should have:

- [x] Git repository initialized
- [x] DVC initialized and tracking data
- [x] Dataset downloaded (~25,000 images)
- [x] Data preprocessed and organized
- [x] `data/raw.dvc` file (Git tracks this, not the actual data)
- [x] `data/processed.dvc` file
- [x] Model trained successfully
- [x] `models/best_model.pth` file
- [x] MLflow experiment with logged runs
- [x] Confusion matrix and metrics in MLflow

## 🐛 Common Issues & Solutions

### Issue: "kaggle.json not found"
**Solution:**
```bash
ls ~/.kaggle/kaggle.json  # Should exist
chmod 600 ~/.kaggle/kaggle.json
```

### Issue: "CUDA out of memory"
**Solution:** Edit `configs/config.yaml`:
```yaml
data:
  batch_size: 16  # Reduce from 32 to 16 or 8
```

### Issue: "Module not found"
**Solution:**
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt
```

### Issue: Training is slow
**Solutions:**
- Use GPU if available (PyTorch will auto-detect)
- Reduce epochs in config.yaml
- Use smaller dataset for testing (reduce images in data/raw/train)

## 📁 Key Files After M1

```
cats-dogs-mlops/
├── data/
│   ├── raw.dvc                    # DVC tracks raw data
│   ├── processed.dvc              # DVC tracks processed data
│   ├── raw/                       # ~25K images (ignored by git)
│   └── processed/                 # Preprocessed images (ignored by git)
├── models/
│   └── best_model.pth            # Your trained model!
├── mlruns/                        # MLflow experiment data
│   └── [experiment_id]/
│       └── [run_id]/
│           ├── params/            # Logged parameters
│           ├── metrics/           # Logged metrics
│           └── artifacts/         # Model & confusion matrix
└── configs/config.yaml            # All hyperparameters
```

## 🎯 Expected Results

After training, you should see:
- **Train Accuracy:** ~75-85%
- **Validation Accuracy:** ~75-80%
- **Test Accuracy:** ~75-80%
- **Training Time:** 20-40 minutes (CPU), 5-10 minutes (GPU)

## ⏭️ Next Steps: M2

After completing M1, you're ready for:
- **M2:** Create FastAPI inference service
- **M2:** Build Docker container
- **M3:** Set up CI/CD pipeline

## 💡 Pro Tips

1. **Start with small dataset first** - Move only 1000 images to test:
   ```bash
   # Before running scripts, limit dataset
   mkdir data/raw/train_small
   cp data/raw/train/cat.{0..499}.jpg data/raw/train_small/
   cp data/raw/train/dog.{0..499}.jpg data/raw/train_small/
   ```

2. **Use tmux/screen** for long training:
   ```bash
   tmux new -s training
   python src/models/train.py
   # Detach: Ctrl+B then D
   # Reattach: tmux attach -t training
   ```

3. **Monitor GPU usage:**
   ```bash
   watch -n 1 nvidia-smi  # If you have GPU
   ```

## 📞 Need Help?

Check these files:
- `M1_EXECUTION_GUIDE.md` - Detailed step-by-step guide
- `README.md` - Full project documentation
- `SETUP_GUIDE.md` - Detailed setup instructions

Good luck! 🚀
