# Step-by-Step Setup and Execution Guide

## Complete MLOps Pipeline Implementation

This guide will walk you through implementing all 5 modules (M1-M5) of the assignment.

---

## Prerequisites

### On your Cloud VM:
```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python 3.10
sudo apt install python3.10 python3.10-venv python3-pip -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
newgrp docker

# Install kubectl (for Kubernetes deployment)
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl

# Install minikube (local Kubernetes)
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Install Git
sudo apt install git -y
```

---

## Module 1: Model Development & Experiment Tracking (10M)

### Step 1: Initial Setup

```bash
# Clone/create your repository
git init cats-dogs-mlops
cd cats-dogs-mlops

# Copy all files from this directory to your repo
# (Or clone from GitHub if you've pushed the code)

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Step 2: Set up Kaggle API

```bash
# Create Kaggle directory
mkdir -p ~/.kaggle

# Upload your kaggle.json file to the VM
# (Download from https://www.kaggle.com/settings -> API -> Create New API Token)

# Set permissions
chmod 600 ~/.kaggle/kaggle.json
```

### Step 3: Initialize Git and DVC

```bash
# Initialize Git
git add .
git commit -m "Initial commit: Project structure"

# Create GitHub repository and push
git remote add origin <your-github-repo-url>
git push -u origin main

# Initialize DVC
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

### Step 4: Download and Preprocess Data

```bash
# Download dataset from Kaggle
python src/data/download_data.py

# Preprocess and organize data
python src/data/preprocess.py

# Add data to DVC tracking
dvc add data/raw
dvc add data/processed

# Commit DVC files
git add data/.gitignore data/raw.dvc data/processed.dvc
git commit -m "Add data with DVC tracking"
git push
```

### Step 5: Train Model with MLflow

```bash
# Start MLflow UI (in a separate terminal/tmux session)
mlflow ui --host 0.0.0.0 --port 5000

# Train the model
python src/models/train.py --model SimpleCNN

# Or train ResNet baseline
python src/models/train.py --model ResNet18

# View results
# Open http://<your-vm-ip>:5000 in browser
```

### Step 6: Commit Model Artifacts

```bash
# Add trained model to DVC
dvc add models/best_model.pth

# Commit
git add models/.gitignore models/best_model.pth.dvc .gitignore
git commit -m "Add trained model with DVC"
git push

# Push DVC files to remote (optional - set up DVC remote first)
# dvc remote add -d myremote <remote-url>
# dvc push
```

**M1 Deliverables:**
- ✅ Git repository with code
- ✅ DVC tracking for data and models
- ✅ Trained model saved
- ✅ MLflow experiment tracking

---

## Module 2: Model Packaging & Containerization (10M)

### Step 1: Test API Locally

```bash
# Run FastAPI server
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# In another terminal, test endpoints
curl http://localhost:8000/health

# Test with a sample image
curl -X POST http://localhost:8000/predict \
  -F "file=@data/processed/test/cats/cat.1.jpg"
```

### Step 2: Build Docker Image

```bash
# Build Docker image
docker build -t cats-dogs-classifier:latest .

# Run container
docker run -d -p 8000:8000 --name cats-dogs-api cats-dogs-classifier:latest

# Check logs
docker logs cats-dogs-api

# Test the containerized API
curl http://localhost:8000/health
```

### Step 3: Test Predictions

```bash
# Using curl
curl -X POST http://localhost:8000/predict \
  -F "file=@data/processed/test/cats/cat.1.jpg"

# Or use Postman to test:
# POST http://localhost:8000/predict
# Body: form-data, key="file", value=<select image file>
```

**M2 Deliverables:**
- ✅ FastAPI REST API with health check and prediction endpoints
- ✅ requirements.txt with pinned versions
- ✅ Dockerfile for containerization
- ✅ Successfully running containerized service

---

## Module 3: CI Pipeline (10M)

### Step 1: Run Tests Locally

```bash
# Run unit tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# View coverage report
# Open htmlcov/index.html in browser
```

### Step 2: Set up GitHub Secrets

Go to GitHub repo → Settings → Secrets and variables → Actions → New repository secret

Add the following secrets:
- `DOCKER_USERNAME`: Your Docker Hub username
- `DOCKER_PASSWORD`: Your Docker Hub password/token

### Step 3: Push to GitHub to Trigger CI

```bash
# Make a small change
echo "# CI Test" >> README.md

# Commit and push
git add README.md
git commit -m "Trigger CI pipeline"
git push origin main

# Watch the CI pipeline run in GitHub Actions tab
```

### Step 4: Verify Docker Image

```bash
# After CI completes, pull the image
docker pull <your-dockerhub-username>/cats-dogs-classifier:latest

# Run it
docker run -p 8000:8000 <your-dockerhub-username>/cats-dogs-classifier:latest
```

**M3 Deliverables:**
- ✅ Unit tests for preprocessing functions
- ✅ Unit tests for inference functions
- ✅ GitHub Actions CI pipeline
- ✅ Docker image published to registry

---

## Module 4: CD Pipeline & Deployment (10M)

### Option A: Kubernetes Deployment (Recommended)

#### Step 1: Start Minikube

```bash
# Start minikube
minikube start --driver=docker

# Verify
kubectl get nodes
```

#### Step 2: Update Deployment YAML

```bash
# Edit deployment/kubernetes/deployment.yaml
# Replace <DOCKER_USERNAME> with your actual Docker Hub username
sed -i 's/<DOCKER_USERNAME>/your-username/g' deployment/kubernetes/deployment.yaml
```

#### Step 3: Deploy to Kubernetes

```bash
# Apply deployment
kubectl apply -f deployment/kubernetes/deployment.yaml

# Check deployment
kubectl get deployments
kubectl get pods
kubectl get services

# Wait for pods to be ready
kubectl wait --for=condition=ready pod -l app=cats-dogs-classifier --timeout=300s
```

#### Step 4: Access the Service

```bash
# Get service URL
minikube service cats-dogs-service --url

# Or port-forward
kubectl port-forward service/cats-dogs-service 8000:8000

# Test
curl http://localhost:8000/health
```

#### Step 5: Run Smoke Tests

```bash
# Make script executable
chmod +x scripts/smoke_test.sh

# Run smoke tests
./scripts/smoke_test.sh

# Or with custom URL
API_URL=http://localhost:8000 ./scripts/smoke_test.sh
```

### Option B: Docker Compose Deployment

```bash
# Start services
docker-compose -f deployment/docker-compose.yml up -d

# Check status
docker-compose -f deployment/docker-compose.yml ps

# View logs
docker-compose -f deployment/docker-compose.yml logs -f cats-dogs-api

# Run smoke tests
./scripts/smoke_test.sh

# Stop services
docker-compose -f deployment/docker-compose.yml down
```

**M4 Deliverables:**
- ✅ Kubernetes deployment manifests (or docker-compose.yml)
- ✅ CD pipeline configuration
- ✅ Successfully deployed service
- ✅ Smoke tests passing

---

## Module 5: Monitoring, Logs & Final Submission (10M)

### Step 1: Check Logs

```bash
# Kubernetes logs
kubectl logs -l app=cats-dogs-classifier --tail=100 -f

# Docker Compose logs
docker-compose -f deployment/docker-compose.yml logs cats-dogs-api

# Check metrics endpoint
curl http://localhost:8000/metrics
```

### Step 2: Generate Test Traffic

```bash
# Send some test requests
for i in {1..10}; do
  curl -X POST http://localhost:8000/predict \
    -F "file=@data/processed/test/cats/cat.$i.jpg"
  sleep 1
done

# Check metrics again
curl http://localhost:8000/metrics
```

### Step 3: Prepare Final Submission

```bash
# Create submission directory
mkdir -p submission

# Copy all necessary files
cp -r src/ submission/
cp -r tests/ submission/
cp -r deployment/ submission/
cp -r configs/ submission/
cp -r .github/ submission/
cp requirements.txt Dockerfile setup.py README.md submission/
cp scripts/smoke_test.sh submission/

# If model is small enough, include it
cp models/best_model.pth submission/models/ 2>/dev/null || echo "Model too large, share via link"

# Create zip file
cd submission
zip -r ../cats-dogs-mlops-submission.zip .
cd ..

echo "Submission package created: cats-dogs-mlops-submission.zip"
```

### Step 4: Record Demo Video

Record a screen recording (max 5 minutes) showing:

1. **Code Change** (30 sec)
   - Make a small code change
   - Commit and push to GitHub

2. **CI Pipeline** (1 min)
   - Show GitHub Actions running
   - Tests passing
   - Docker image being built and pushed

3. **Deployment** (1 min)
   - Show deployment update
   - Pods restarting in Kubernetes
   - Service becoming ready

4. **Testing** (1.5 min)
   - Run smoke tests
   - Make API calls via curl or Postman
   - Show predictions working

5. **Monitoring** (1 min)
   - Show MLflow experiments
   - Show API logs
   - Show metrics endpoint

**Tools for recording:**
- **Linux**: OBS Studio, SimpleScreenRecorder
- **Mac**: QuickTime, OBS Studio
- **Windows**: OBS Studio, Windows Game Bar

**M5 Deliverables:**
- ✅ Request/response logging in API
- ✅ Metrics tracking
- ✅ Submission ZIP file
- ✅ Demo video (<5 minutes)

---

## Final Checklist

### Code & Configuration
- [ ] All source code in `src/`
- [ ] Unit tests in `tests/`
- [ ] Dockerfile
- [ ] requirements.txt with pinned versions
- [ ] CI/CD pipeline files (.github/workflows/)
- [ ] Kubernetes manifests or docker-compose.yml
- [ ] README with instructions

### M1: Model Development & Experiment Tracking
- [ ] Git repository initialized
- [ ] DVC configured for data versioning
- [ ] Dataset downloaded and preprocessed
- [ ] Model trained and saved
- [ ] MLflow experiment tracking logs

### M2: Model Packaging & Containerization
- [ ] FastAPI service with /health and /predict endpoints
- [ ] Dockerfile created
- [ ] Docker image builds successfully
- [ ] Container runs and serves predictions

### M3: CI Pipeline
- [ ] Unit tests for preprocessing (test_preprocess.py)
- [ ] Unit tests for inference (test_inference.py)
- [ ] GitHub Actions CI pipeline
- [ ] Tests run automatically on push
- [ ] Docker image published to registry

### M4: CD Pipeline & Deployment
- [ ] Deployment target configured (Kubernetes/Docker Compose)
- [ ] Deployment manifests created
- [ ] Auto-deployment working
- [ ] Smoke tests implemented and passing

### M5: Monitoring & Submission
- [ ] Request/response logging enabled
- [ ] Metrics endpoint working
- [ ] Submission ZIP created
- [ ] Demo video recorded (<5 minutes)

---

## Troubleshooting

### Common Issues

**Issue: Kaggle download fails**
```bash
# Check kaggle.json exists and has correct permissions
ls -la ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

**Issue: Model not loading in API**
```bash
# Check model file exists
ls -lh models/best_model.pth

# Check model path in config
cat configs/config.yaml | grep model_path
```

**Issue: Docker build fails**
```bash
# Build with more verbose output
docker build -t cats-dogs-classifier:latest . --no-cache --progress=plain
```

**Issue: Kubernetes pods not starting**
```bash
# Check pod status
kubectl describe pod <pod-name>

# Check logs
kubectl logs <pod-name>
```

**Issue: Out of memory during training**
```bash
# Reduce batch size in configs/config.yaml
# Change batch_size from 32 to 16 or 8
```

---

## Tips for Success

1. **Test everything locally first** before deploying
2. **Use tmux or screen** for long-running processes
3. **Monitor resource usage** (`htop`, `nvidia-smi` if using GPU)
4. **Commit frequently** with meaningful messages
5. **Document any deviations** from the standard setup
6. **Keep the demo video concise** - focus on the workflow

---

## Support Resources

- **PyTorch Documentation**: https://pytorch.org/docs/
- **FastAPI Documentation**: https://fastapi.tiangolo.com/
- **MLflow Documentation**: https://mlflow.org/docs/latest/
- **DVC Documentation**: https://dvc.org/doc
- **Kubernetes Documentation**: https://kubernetes.io/docs/

Good luck with your assignment! 🚀
