#!/usr/bin/env python3
"""
Predict flower name from an image using a trained neural network.

Basic usage: python predict.py /path/to/image checkpoint
"""

import argparse
import torch
from torch import nn
from torchvision import models, transforms
from collections import OrderedDict
import json
import numpy as np
from PIL import Image

def get_input_args():
    """Get command line arguments for prediction script"""
    parser = argparse.ArgumentParser(description='Predict flower class from an image')
    
    # Required arguments
    parser.add_argument('input', type=str, help='Path to input image')
    parser.add_argument('checkpoint', type=str, help='Path to checkpoint file')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=1,
                       help='Return top K most likely classes')
    parser.add_argument('--category_names', type=str, default=None,
                       help='Path to JSON file mapping categories to names')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for inference if available')
    
    return parser.parse_args()

def load_checkpoint(filepath):
    """Load checkpoint and rebuild the model"""
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=True)
    
    # Create model based on architecture
    arch = checkpoint['arch']
    if arch == 'vgg13':
        model = models.vgg13(weights='VGG13_Weights.DEFAULT')
    elif arch == 'vgg16':
        model = models.vgg16(weights='VGG16_Weights.DEFAULT')
    elif arch == 'vgg19':
        model = models.vgg19(weights='VGG19_Weights.DEFAULT')
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    
    # Freeze feature parameters
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Rebuild classifier
    classifier = nn.Sequential(OrderedDict([
        ('fc1', nn.Linear(checkpoint['input_size'], checkpoint['hidden_layers'][0])),
        ('relu1', nn.ReLU(inplace=True)),
        ('drop1', nn.Dropout(0.5)),
        ('fc2', nn.Linear(checkpoint['hidden_layers'][0], checkpoint['output_size'])),
        ('output', nn.LogSoftmax(dim=1)),
    ]))
    
    model.classifier = classifier
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']
    
    return model

def process_image(image_path):
    """Process a PIL image for use in a PyTorch model"""
    # Load the image
    image = Image.open(image_path)
    
    # Resize keeping aspect ratio
    if image.size[0] > image.size[1]:
        size = (int(256 * image.size[0] / image.size[1]), 256)
    else:
        size = (256, int(256 * image.size[1] / image.size[0]))
    
    image = image.resize(size, Image.Resampling.LANCZOS)
    
    # Crop center 224x224
    left = (image.width - 224) / 2
    top = (image.height - 224) / 2
    right = (image.width + 224) / 2
    bottom = (image.height + 224) / 2
    image = image.crop((left, top, right, bottom))
    
    # Convert to numpy array and normalize
    np_image = np.array(image) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_image = (np_image - mean) / std
    
    # Transpose color channel to first dimension
    np_image = np_image.transpose((2, 0, 1))
    
    return np_image

def predict(image_path, model, topk, device):
    """Predict the class (or classes) of an image using a trained model"""
    # Process image
    image = process_image(image_path)
    image = torch.from_numpy(image).type(torch.FloatTensor)
    image = image.unsqueeze(0).to(device)  # Add batch dimension
    
    model.to(device)
    model.eval()
    
    with torch.no_grad():
        output = model.forward(image)
    
    # Calculate probabilities
    ps = torch.exp(output)
    top_p, top_class = ps.topk(topk, dim=1)
    
    # Convert indices to classes
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    top_class = [idx_to_class[idx] for idx in top_class.cpu().numpy()[0]]
    
    return top_p.cpu().numpy()[0], top_class

def load_category_names(category_names_path):
    """Load category names from JSON file"""
    if category_names_path:
        with open(category_names_path, 'r') as f:
            cat_to_name = json.load(f)
        return cat_to_name
    return None

def main():
    """Main function"""
    # Get command line arguments
    args = get_input_args()
    
    # Set device
    if args.gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        if args.gpu and not torch.cuda.is_available():
            print("GPU requested but not available. Using CPU instead.")
    
    print(f"Loading model from {args.checkpoint}")
    model = load_checkpoint(args.checkpoint)
    
    print(f"Processing image: {args.input}")
    probs, classes = predict(args.input, model, args.top_k, device)
    
    # Load category names if provided
    cat_to_name = load_category_names(args.category_names)
    
    # Display results
    print(f"\nTop {args.top_k} predictions:")
    print("-" * 40)
    
    for i in range(len(probs)):
        class_num = classes[i]
        probability = probs[i]
        
        if cat_to_name:
            flower_name = cat_to_name.get(class_num, f"Class {class_num}")
            print(f"{flower_name}: {probability:.4f}")
        else:
            print(f"Class {class_num}: {probability:.4f}")
    
    # Display the most likely class
    top_class = classes[0]
    top_prob = probs[0]
    
    if cat_to_name:
        top_name = cat_to_name.get(top_class, f"Class {top_class}")
        print(f"\nMost likely class: {top_name} (Class {top_class}) with probability {top_prob:.4f}")
    else:
        print(f"\nMost likely class: {top_class} with probability {top_prob:.4f}")

if __name__ == '__main__':
    main()
