import pytest
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.models.classifier import get_model
from src.config import NUM_CLASSES

def test_model_output_shape():
    model = get_model(pretrained=False)
    # Batch = 2, RGB = 3, Size = 224x224
    dummy_input = torch.randn(2, 3, 224, 224)
    model.eval()
    
    with torch.no_grad():
        output = model(dummy_input)
        
    assert output.shape == (2, NUM_CLASSES), f"Expected shape (2, {NUM_CLASSES}), got {output.shape}"
