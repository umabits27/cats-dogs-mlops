"""
Unit tests for model inference
"""
import pytest
import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.model import SimpleCNN, ResNetBaseline, get_model, count_parameters


class TestModelInference:
    """Test suite for model inference"""
    
    def test_simple_cnn_creation(self):
        """Test SimpleCNN model creation"""
        model = SimpleCNN(num_classes=2, dropout=0.5)
        
        assert model is not None
        assert isinstance(model, SimpleCNN)
    
    def test_simple_cnn_forward_pass(self):
        """Test SimpleCNN forward pass"""
        model = SimpleCNN(num_classes=2)
        model.eval()
        
        # Create dummy input
        x = torch.randn(1, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (1, 2)
    
    def test_simple_cnn_batch_inference(self):
        """Test SimpleCNN with batch input"""
        model = SimpleCNN(num_classes=2)
        model.eval()
        
        # Create batch input
        batch_size = 4
        x = torch.randn(batch_size, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, 2)
    
    def test_resnet_creation(self):
        """Test ResNet model creation"""
        model = ResNetBaseline(num_classes=2, pretrained=False)
        
        assert model is not None
        assert isinstance(model, ResNetBaseline)
    
    def test_resnet_forward_pass(self):
        """Test ResNet forward pass"""
        model = ResNetBaseline(num_classes=2, pretrained=False)
        model.eval()
        
        # Create dummy input
        x = torch.randn(1, 3, 224, 224)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (1, 2)
    
    def test_get_model_factory(self):
        """Test model factory function"""
        # Test SimpleCNN
        model1 = get_model("SimpleCNN", num_classes=2)
        assert isinstance(model1, SimpleCNN)
        
        # Test ResNet18
        model2 = get_model("ResNet18", num_classes=2)
        assert isinstance(model2, ResNetBaseline)
    
    def test_get_model_invalid_name(self):
        """Test model factory with invalid name"""
        with pytest.raises(ValueError):
            get_model("InvalidModel")
    
    def test_count_parameters(self):
        """Test parameter counting"""
        model = SimpleCNN(num_classes=2)
        param_count = count_parameters(model)
        
        assert param_count > 0
        assert isinstance(param_count, int)
    
    def test_model_output_range(self):
        """Test that model outputs are in reasonable range"""
        model = SimpleCNN(num_classes=2)
        model.eval()
        
        x = torch.randn(1, 3, 224, 224)
        
        with torch.no_grad():
            output = model(x)
            probabilities = torch.softmax(output, dim=1)
        
        # Check probabilities sum to 1
        assert torch.allclose(probabilities.sum(), torch.tensor(1.0), atol=1e-6)
        
        # Check probabilities are in [0, 1]
        assert (probabilities >= 0).all()
        assert (probabilities <= 1).all()
    
    def test_model_deterministic(self):
        """Test that model is deterministic in eval mode"""
        model = SimpleCNN(num_classes=2)
        model.eval()
        
        # Set seed for reproducibility
        torch.manual_seed(42)
        x = torch.randn(1, 3, 224, 224)
        
        # First forward pass
        with torch.no_grad():
            output1 = model(x)
        
        # Second forward pass with same input
        with torch.no_grad():
            output2 = model(x)
        
        # Outputs should be identical
        assert torch.allclose(output1, output2)
    
    def test_model_on_different_devices(self):
        """Test model on CPU (and GPU if available)"""
        model = SimpleCNN(num_classes=2)
        
        # Test on CPU
        model_cpu = model.to('cpu')
        x_cpu = torch.randn(1, 3, 224, 224).to('cpu')
        
        with torch.no_grad():
            output_cpu = model_cpu(x_cpu)
        
        assert output_cpu.device.type == 'cpu'
        
        # Test on GPU if available
        if torch.cuda.is_available():
            model_gpu = model.to('cuda')
            x_gpu = torch.randn(1, 3, 224, 224).to('cuda')
            
            with torch.no_grad():
                output_gpu = model_gpu(x_gpu)
            
            assert output_gpu.device.type == 'cuda'
    
    def test_model_different_dropout_rates(self):
        """Test model with different dropout rates"""
        for dropout in [0.0, 0.3, 0.5, 0.7]:
            model = SimpleCNN(num_classes=2, dropout=dropout)
            
            # Just check it creates successfully
            assert model is not None
            
            # Check forward pass works
            x = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (1, 2)
    
    def test_model_gradient_flow(self):
        """Test that gradients flow through the model"""
        model = SimpleCNN(num_classes=2)
        model.train()  # Training mode
        
        x = torch.randn(1, 3, 224, 224, requires_grad=True)
        output = model(x)
        
        # Compute loss and backward
        loss = output.sum()
        loss.backward()
        
        # Check that input has gradients
        assert x.grad is not None
    
    def test_prediction_consistency(self):
        """Test prediction consistency across multiple runs"""
        model = SimpleCNN(num_classes=2)
        model.eval()
        
        torch.manual_seed(42)
        x = torch.randn(5, 3, 224, 224)
        
        predictions = []
        for _ in range(3):
            with torch.no_grad():
                output = model(x)
                _, predicted = torch.max(output, 1)
                predictions.append(predicted)
        
        # All predictions should be the same
        for i in range(1, len(predictions)):
            assert torch.equal(predictions[0], predictions[i])


class TestModelSaveLoad:
    """Test model saving and loading"""
    
    def test_save_and_load_model(self, tmp_path):
        """Test saving and loading model checkpoint"""
        # Create and save model
        model = SimpleCNN(num_classes=2)
        save_path = tmp_path / "test_model.pth"
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {'num_classes': 2, 'dropout': 0.5}
        }, save_path)
        
        # Load model
        loaded_model = SimpleCNN(num_classes=2)
        checkpoint = torch.load(save_path, map_location='cpu')
        loaded_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Compare outputs
        x = torch.randn(1, 3, 224, 224)
        
        model.eval()
        loaded_model.eval()
        
        with torch.no_grad():
            output1 = model(x)
            output2 = loaded_model(x)
        
        assert torch.allclose(output1, output2, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
