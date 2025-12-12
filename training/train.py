
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import time

# Adjust imports based on where script is run from (assuming root)
import sys
sys.path.append(os.getcwd())

from data.dataset import ActionDataset
from data.transforms import get_transforms
from models.system import ActionRecognitionSystem

def train_one_epoch(model, loader, criterion_cls, optimizer, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    correct_curr = 0
    correct_next = 0
    total = 0
    
    start_time = time.time()
    
    for i, (video, label, next_label) in enumerate(loader):
        video = video.to(device)
        label = label.to(device)
        next_label = next_label.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            # forward
            curr_logits, next_logits = model(video)
            
            # loss
            loss_curr = criterion_cls(curr_logits, label)
            
            # Simple handling for next_label
            # If next_label is valid (>=0), compute loss, otherwise ignore or 0
            # Assuming dataset returns valid labels for now
            loss_next = criterion_cls(next_logits, next_label)
            
            loss = loss_curr + loss_next
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        
        # metrics
        _, pred_curr = curr_logits.max(1)
        _, pred_next = next_logits.max(1)
        
        total += label.size(0)
        correct_curr += pred_curr.eq(label).sum().item()
        correct_next += pred_next.eq(next_label).sum().item()
        
        if i % 10 == 0:
            print(f"Epoch [{epoch}], Step [{i}/{len(loader)}], Loss: {loss.item():.4f}")
            
    epoch_loss = running_loss / len(loader)
    acc_curr = 100 * correct_curr / total
    acc_next = 100 * correct_next / total
    
    print(f"Epoch {epoch} finished in {time.time() - start_time:.2f}s")
    print(f"Train Loss: {epoch_loss:.4f}, Curr Acc: {acc_curr:.2f}%, Next Acc: {acc_next:.2f}%")
    
    return epoch_loss, acc_curr, acc_next

def validate(model, loader, criterion_cls, device):
    model.eval()
    running_loss = 0.0
    correct_curr = 0
    correct_next = 0
    total = 0
    
    with torch.no_grad():
        for video, label, next_label in loader:
            video = video.to(device)
            label = label.to(device)
            next_label = next_label.to(device)
            
            curr_logits, next_logits = model(video)
            
            loss_curr = criterion_cls(curr_logits, label)
            loss_next = criterion_cls(next_logits, next_label)
            loss = loss_curr + loss_next
            
            running_loss += loss.item()
            
            _, pred_curr = curr_logits.max(1)
            _, pred_next = next_logits.max(1)
            
            total += label.size(0)
            correct_curr += pred_curr.eq(label).sum().item()
            correct_next += pred_next.eq(next_label).sum().item()
            
    epoch_loss = running_loss / len(loader)
    acc_curr = 100 * correct_curr / total
    acc_next = 100 * correct_next / total
    
    print(f"Val Loss: {epoch_loss:.4f}, Curr Acc: {acc_curr:.2f}%, Next Acc: {acc_next:.2f}%")
    return epoch_loss, acc_curr, acc_next

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--train_meta', type=str, required=True)
    parser.add_argument('--val_meta', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_classes', type=int, default=101)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Datasets
    train_transform = get_transforms('train')
    val_transform = get_transforms('val')
    
    train_dataset = ActionDataset(args.train_meta, args.data_root, transform=train_transform)
    val_dataset = ActionDataset(args.val_meta, args.data_root, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Model
    model = ActionRecognitionSystem(num_classes=args.num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scaler = GradScaler()
    
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        train_loss, train_acc, _ = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
        val_loss, val_acc, _ = validate(model, val_loader, criterion, device)
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print("Saved new best model.")
            
        # Save latest
        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'latest.pth'))

if __name__ == '__main__':
    main()
