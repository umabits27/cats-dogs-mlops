# Cats vs Dogs MLOps Pipeline

End-to-end MLOps pipeline for binary image classification (Cats vs Dogs) for a pet adoption platform.

## Project Structure
```
cats-dogs-mlops/
├── data/                          # Data directory (tracked by DVC)
│   ├── raw/                       # Raw downloaded data
│   ├── processed/                 # Preprocessed data
│   └── .gitkeep
├── models/                        # Saved models
│   └── .gitkeep
├── notebooks/                     # Jupyter notebooks for exploration
│   └── exploratory_analysis.ipynb
├── src/                           # Source code
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download_data.py       # Download Kaggle dataset
│   │   └── preprocess.py          # Data preprocessing utilities
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model.py               # Model architecture
│   │   └── train.py               # Training script
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI application
│   │   └── schemas.py             # Pydantic schemas
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Utility functions
├── tests/                         # Unit tests
│   ├── __init__.py
│   ├── test_preprocess.py
│   └── test_inference.py
├── deployment/                    # Deployment configurations
│   ├── kubernetes/
│   │   ├── deployment.yaml
│   │   └── service.yaml
│   └── docker-compose.yml
├── .github/
│   └── workflows/
│       ├── ci.yml                 # CI pipeline
│       └── cd.yml                 # CD pipeline
├── configs/                       # Configuration files
│   └── config.yaml
├── scripts/                       # Utility scripts
│   ├── smoke_test.sh
│   └── setup_dvc.sh
├── .dvc/                          # DVC configuration
├── .gitignore
├── .dvcignore
├── Dockerfile
├── requirements.txt
├── setup.py
└── README.md
```

## Setup Instructions

### 1. Prerequisites
- Python 3.8+
- Docker
- Git
- Kaggle account and API credentials
- MLflow (for experiment tracking)

### 2. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd cats-dogs-mlops

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### 3. Kaggle Setup

```bash
# Create ~/.kaggle directory
mkdir -p ~/.kaggle

# Place your kaggle.json in ~/.kaggle/
# Download from: https://www.kaggle.com/settings -> API -> Create New API Token
chmod 600 ~/.kaggle/kaggle.json
```

### 4. Data Download & Preprocessing

```bash
# Download dataset
python src/data/download_data.py

# Preprocess data
python src/data/preprocess.py
```

### 5. Initialize DVC

```bash
# Initialize DVC
dvc init

# Add data to DVC
dvc add data/raw
dvc add data/processed

# Commit to git
git add data/.gitignore data/raw.dvc data/processed.dvc .dvc
git commit -m "Initialize DVC and add data"
```

### 6. Train Model with MLflow

```bash
# Start MLflow UI (in a separate terminal)
mlflow ui --port 5000

# Train model
python src/models/train.py
```

### 7. Run API Locally

```bash
# Run FastAPI server
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# API will be available at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### 8. Build and Run Docker Container

```bash
# Build Docker image
docker build -t cats-dogs-classifier:latest .

# Run container
docker run -p 8000:8000 cats-dogs-classifier:latest
```

### 9. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### 10. Deploy to Kubernetes (Local)

```bash
# Start minikube
minikube start

# Apply Kubernetes manifests
kubectl apply -f deployment/kubernetes/

# Check deployment
kubectl get pods
kubectl get services

# Access service
minikube service cats-dogs-service
```

## CI/CD Pipeline

The project uses GitHub Actions for CI/CD:

- **CI Pipeline** (`.github/workflows/ci.yml`): Runs on every push
  - Runs tests
  - Builds Docker image
  - Pushes to Docker Hub

- **CD Pipeline** (`.github/workflows/cd.yml`): Runs on main branch
  - Deploys to Kubernetes
  - Runs smoke tests

## Module Completion Checklist

- [M1] Model Development & Experiment Tracking
  - [ ] Git setup for code versioning
  - [ ] DVC setup for data versioning
  - [ ] Baseline CNN model implementation
  - [ ] MLflow experiment tracking

- [M2] Model Packaging & Containerization
  - [ ] FastAPI REST API with health check and prediction endpoints
  - [ ] requirements.txt with pinned versions
  - [ ] Dockerfile for containerization

- [M3] CI Pipeline
  - [ ] Unit tests for preprocessing
  - [ ] Unit tests for inference
  - [ ] GitHub Actions CI pipeline
  - [ ] Docker image publishing to registry

- [M4] CD Pipeline & Deployment
  - [ ] Kubernetes deployment manifests
  - [ ] CD pipeline with auto-deployment
  - [ ] Post-deployment smoke tests

- [M5] Monitoring & Logs
  - [ ] Request/response logging
  - [ ] Basic metrics tracking
  - [ ] Final submission package

## API Endpoints

- `GET /`: Health check
- `GET /health`: Detailed health status
- `POST /predict`: Predict cat or dog from image
  - Input: Base64 encoded image or image file
  - Output: Prediction (cat/dog) with confidence scores

## Model Details

- **Architecture**: Simple CNN
- **Input**: 224x224 RGB images
- **Output**: Binary classification (Cat vs Dog)
- **Framework**: PyTorch
- **Training Split**: 80% train, 10% validation, 10% test

## Monitoring

- Request count and latency tracked in logs
- MLflow for model performance tracking
- Basic Prometheus metrics (optional)

## License

MIT License
