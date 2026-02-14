"""
Training script with MLflow experiment tracking
"""
import os
import sys
from pathlib import Path
import yaml
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import mlflow
import mlflow.pytorch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.preprocess import load_config, get_dataloaders
from src.models.model import get_model, count_parameters


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    val_loss = running_loss / len(val_loader)
    val_acc = accuracy_score(all_labels, all_preds)
    
    # Additional metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'loss': val_loss,
        'accuracy': val_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels
    }


def train_model(config, model_name="SimpleCNN"):
    """Main training function with MLflow tracking"""
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Get dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(config)
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print(f"\nCreating {model_name} model...")
    model = get_model(
        model_name=model_name,
        num_classes=config['model']['num_classes'],
        dropout=config['model']['dropout']
    )
    model = model.to(device)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )
    
    # MLflow tracking
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        
        # Log parameters
        mlflow.log_params({
            'model_name': model_name,
            'epochs': config['training']['epochs'],
            'batch_size': config['data']['batch_size'],
            'learning_rate': config['training']['learning_rate'],
            'optimizer': config['training']['optimizer'],
            'dropout': config['model']['dropout'],
            'image_size': config['data']['image_size'],
            'device': str(device),
            'num_parameters': count_parameters(model)
        })
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        patience = config['training']['early_stopping_patience']
        
        print("\nStarting training...")
        for epoch in range(config['training']['epochs']):
            print(f"\nEpoch {epoch+1}/{config['training']['epochs']}")
            
            # Train
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device
            )
            
            # Validate
            val_metrics = validate(model, val_loader, criterion, device)
            
            # Scheduler step
            scheduler.step(val_metrics['loss'])
            
            # Log metrics
            mlflow.log_metrics({
                'train_loss': train_loss,
                'train_accuracy': train_acc,
                'val_loss': val_metrics['loss'],
                'val_accuracy': val_metrics['accuracy'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall'],
                'val_f1': val_metrics['f1'],
            }, step=epoch)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                
                # Save model
                model_dir = Path(config['model']['save_dir'])
                model_dir.mkdir(parents=True, exist_ok=True)
                
                model_path = model_dir / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'val_accuracy': val_metrics['accuracy'],
                    'config': config
                }, model_path)
                
                print(f"Saved best model to {model_path}")
                
                # Log model to MLflow
                mlflow.pytorch.log_model(model, "model")
                
            else:
                patience_counter += 1
                print(f"No improvement. Patience: {patience_counter}/{patience}")
                
                if patience_counter >= patience:
                    print("Early stopping triggered!")
                    break
        
        # Test evaluation
        print("\nEvaluating on test set...")
        test_metrics = validate(model, test_loader, criterion, device)
        
        print(f"\nTest Results:")
        print(f"Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Precision: {test_metrics['precision']:.4f}")
        print(f"Recall: {test_metrics['recall']:.4f}")
        print(f"F1 Score: {test_metrics['f1']:.4f}")
        print(f"\nConfusion Matrix:\n{test_metrics['confusion_matrix']}")
        
        # Log test metrics
        mlflow.log_metrics({
            'test_accuracy': test_metrics['accuracy'],
            'test_precision': test_metrics['precision'],
            'test_recall': test_metrics['recall'],
            'test_f1': test_metrics['f1'],
        })
        
        # Log confusion matrix as artifact
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(test_metrics['confusion_matrix'], annot=True, fmt='d', 
                   cmap='Blues', xticklabels=['Cat', 'Dog'], 
                   yticklabels=['Cat', 'Dog'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        mlflow.log_artifact(cm_path)
        plt.close()
        
        print(f"\nTraining complete! MLflow run ID: {mlflow.active_run().info.run_id}")
        print(f"View results: mlflow ui")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Cats vs Dogs classifier')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--model', type=str, default='SimpleCNN',
                       choices=['SimpleCNN', 'ResNet18'],
                       help='Model architecture to use')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Train model
    train_model(config, model_name=args.model)
