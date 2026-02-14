"""
FastAPI application for Cats vs Dogs classification
"""
import io
import sys
from pathlib import Path
from typing import Dict
import base64
from datetime import datetime

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import yaml

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.model import get_model
from src.data.preprocess import get_transforms


# Load config
def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


config = load_config()

# Initialize FastAPI app
app = FastAPI(
    title="Cats vs Dogs Classifier API",
    description="Binary image classification API for pet adoption platform",
    version="1.0.0"
)

# Global variables
model = None
device = None
transform = None
class_names = ['cat', 'dog']

# Request/Response tracking
request_count = 0
predictions_log = []


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    timestamp: str


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    device: str
    timestamp: str


@app.on_event("startup")
async def load_model():
    """Load model on startup"""
    global model, device, transform
    
    print("Loading model...")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model_path = config['api']['model_path']
    
    if not Path(model_path).exists():
        print(f"Warning: Model not found at {model_path}")
        print("Please train a model first using: python src/models/train.py")
        return
    
    try:
        # Create model architecture
        model = get_model(
            model_name=config['model']['name'],
            num_classes=config['model']['num_classes'],
            dropout=config['model']['dropout']
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        # Load transform
        transform = get_transforms(augment=False)
        
        print(f"Model loaded successfully from {model_path}")
        print(f"Validation accuracy: {checkpoint.get('val_accuracy', 'N/A')}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check"""
    return {
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "device": str(device),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check endpoint"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "device": str(device),
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Predict cat or dog from uploaded image
    
    Args:
        file: Image file (JPEG, PNG)
    
    Returns:
        Prediction with confidence scores
    """
    global request_count, predictions_log
    
    # Check if model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    # Increment request counter
    request_count += 1
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Preprocess
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item()
            
            # Get probabilities for both classes
            probs = probabilities[0].cpu().numpy()
            prob_dict = {
                class_names[i]: float(probs[i]) for i in range(len(class_names))
            }
        
        # Log prediction
        prediction_log = {
            "timestamp": datetime.now().isoformat(),
            "prediction": predicted_class,
            "confidence": confidence_score,
            "filename": file.filename
        }
        predictions_log.append(prediction_log)
        
        # Keep only last 100 predictions in memory
        if len(predictions_log) > 100:
            predictions_log = predictions_log[-100:]
        
        return {
            "prediction": predicted_class,
            "confidence": confidence_score,
            "probabilities": prob_dict,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.post("/predict_base64", response_model=PredictionResponse)
async def predict_base64(image_base64: str):
    """
    Predict from base64 encoded image
    
    Args:
        image_base64: Base64 encoded image string
    
    Returns:
        Prediction with confidence scores
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Decode base64
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Preprocess
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item()
            
            probs = probabilities[0].cpu().numpy()
            prob_dict = {
                class_names[i]: float(probs[i]) for i in range(len(class_names))
            }
        
        return {
            "prediction": predicted_class,
            "confidence": confidence_score,
            "probabilities": prob_dict,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.get("/metrics")
async def get_metrics():
    """Get basic metrics"""
    return {
        "total_requests": request_count,
        "recent_predictions": predictions_log[-10:] if predictions_log else [],
        "model_status": "loaded" if model is not None else "not_loaded"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config['api']['host'],
        port=config['api']['port']
    )
