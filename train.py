#!/usr/bin/env python3
"""
Train a new network on a dataset and save the model as a checkpoint.

Basic usage: python train.py data_directory
"""

import argparse
import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from collections import OrderedDict
import json

def get_input_args():
    """Get command line arguments for training script"""
    parser = argparse.ArgumentParser(description='Train a neural network on flower images')
    
    # Required argument
    parser.add_argument('data_dir', type=str, help='Path to the dataset directory')
    
    # Optional arguments
    parser.add_argument('--save_dir', type=str, default='.', 
                       help='Directory to save checkpoints')
    parser.add_argument('--arch', type=str, default='vgg16',
                       choices=['vgg13', 'vgg16', 'vgg19'],
                       help='Model architecture')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate for training')
    parser.add_argument('--hidden_units', type=int, default=4096,
                       help='Number of hidden units in classifier')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for training if available')
    
    return parser.parse_args()

def load_data(data_dir):
    """Load and preprocess the data"""
    train_dir = data_dir + '/train'
    valid_dir = data_dir + '/valid'
    test_dir = data_dir + '/test'
    
    # Define transforms
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
    
    valid_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
    
    # Load datasets
    train_data = datasets.ImageFolder(train_dir, transform=train_transforms)
    valid_data = datasets.ImageFolder(valid_dir, transform=valid_transforms)
    test_data = datasets.ImageFolder(test_dir, transform=valid_transforms)
    
    # Create data loaders
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
    validloader = torch.utils.data.DataLoader(valid_data, batch_size=64)
    testloader = torch.utils.data.DataLoader(test_data, batch_size=64)
    
    return trainloader, validloader, testloader, train_data.class_to_idx

def create_model(arch, hidden_units, num_classes=102):
    """Create and return a pre-trained model with custom classifier"""
    # Load pre-trained model
    if arch == 'vgg13':
        model = models.vgg13(weights='VGG13_Weights.DEFAULT')
    elif arch == 'vgg16':
        model = models.vgg16(weights='VGG16_Weights.DEFAULT')
    elif arch == 'vgg19':
        model = models.vgg19(weights='VGG19_Weights.DEFAULT')
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    
    # Freeze feature extraction parameters
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Get input size for classifier
    in_features = model.classifier[0].in_features
    
    # Create new classifier
    classifier = nn.Sequential(OrderedDict([
        ('fc1', nn.Linear(in_features, hidden_units)),
        ('relu1', nn.ReLU(inplace=True)),
        ('drop1', nn.Dropout(0.5)),
        ('fc2', nn.Linear(hidden_units, num_classes)),
        ('output', nn.LogSoftmax(dim=1)),
    ]))
    
    model.classifier = classifier
    
    return model

def train_model(model, trainloader, validloader, criterion, optimizer, epochs, device, print_every=5):
    """Train the model and print progress"""
    model.to(device)
    model.train()
    
    steps = 0
    running_loss = 0.0
    
    print(f"Training on {device}")
    print("-" * 50)
    
    for epoch in range(epochs):
        for inputs, labels in trainloader:
            steps += 1
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            logps = model(inputs)
            loss = criterion(logps, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if steps % print_every == 0:
                # Validation
                model.eval()
                val_loss = 0.0
                val_acc = 0.0
                val_count = 0
                
                with torch.no_grad():
                    for vinputs, vlabels in validloader:
                        vinputs, vlabels = vinputs.to(device), vlabels.to(device)
                        
                        vlogps = model(vinputs)
                        vloss = criterion(vlogps, vlabels)
                        val_loss += vloss.item()
                        
                        preds = vlogps.argmax(dim=1)
                        equals = (preds == vlabels)
                        val_acc += equals.float().mean().item()
                        val_count += 1
                
                print(f"Epoch {epoch+1}/{epochs} .. "
                      f"Steps: {steps} .. "
                      f"Train loss: {running_loss/print_every:.3f} .. "
                      f"Val loss: {val_loss/val_count:.3f} .. "
                      f"Val acc: {val_acc/val_count:.3f}")
                
                running_loss = 0.0
                model.train()

def save_checkpoint(model, optimizer, epochs, arch, hidden_units, class_to_idx, save_dir):
    """Save model checkpoint"""
    checkpoint = {
        'arch': arch,
        'input_size': model.classifier[0].in_features,
        'output_size': 102,
        'hidden_layers': [hidden_units],
        'state_dict': model.state_dict(),
        'class_to_idx': class_to_idx,
        'optimizer_state_dict': optimizer.state_dict(),
        'epochs': epochs
    }
    
    filepath = f"{save_dir}/checkpoint.pth"
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")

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
    
    print(f"Loading data from {args.data_dir}")
    trainloader, validloader, testloader, class_to_idx = load_data(args.data_dir)
    
    print(f"Creating {args.arch} model with {args.hidden_units} hidden units")
    model = create_model(args.arch, args.hidden_units)
    
    # Set up training
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.learning_rate)
    
    print(f"Starting training for {args.epochs} epochs")
    train_model(model, trainloader, validloader, criterion, optimizer, args.epochs, device)
    
    # Save checkpoint
    save_checkpoint(model, optimizer, args.epochs, args.arch, args.hidden_units, class_to_idx, args.save_dir)
    
    print("Training completed successfully!")

if __name__ == '__main__':
    main()
