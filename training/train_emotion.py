import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image

# Modify path for imports
import sys
sys.path.append(os.getcwd())

from models.emotion import EmotionNet

class FER2013Dataset(Dataset):
    def __init__(self, csv_file, split='Training', transform=None):
        """
        FER2013 CSV format: [emotion, pixels, Usage]
        Usage: Training, PublicTest, PrivateTest
        """
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data['Usage'] == split]
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        pixels = np.fromstring(row['pixels'], sep=' ').astype(np.uint8)
        image = pixels.reshape(48, 48)
        image = Image.fromarray(image).convert("L") # Grayscale
        
        label = int(row['emotion'])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def train(args):
    # Device: Priority MPS
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Training Emotion Model on {device}")
    
    # Transforms
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(), # [0, 1]
    ])
    
    transform_val = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Dataset
    # Expects fer2013.csv in data_root
    csv_path = os.path.join(args.data_root, 'fer2013.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please download FER2013 dataset.")
        return

    train_set = FER2013Dataset(csv_path, split='Training', transform=transform_train)
    val_set = FER2013Dataset(csv_path, split='PublicTest', transform=transform_val)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Model
    model = EmotionNet(num_classes=7).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Loss={running_loss/len(train_loader):.4f}, Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'emotion_best.pth'))
            print("Saved Best Model.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True, help="Folder containing fer2013.csv")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    train(args)
