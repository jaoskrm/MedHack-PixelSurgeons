# src/train.py
import os
import torch
from tqdm import tqdm
import numpy as np

from dataset_combined import get_combined_loaders
from model import UResNet34
from losses import DiceCELoss
from label_config import NUM_CLASSES

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc="Training")
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader.dataset)

def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validation"):
            images = images.to(device)
            masks = masks.to(device)
            
            logits = model(images)
            loss = criterion(logits, masks)
            
            total_loss += loss.item() * images.size(0)
    
    return total_loss / len(loader.dataset)

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "=" * 70)
    print(" TRAINING: GynSurg + Dresden for Gynecologic Laparoscopy")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Classes: {NUM_CLASSES}")
    
    # Load data
    train_loader, val_loader = get_combined_loaders(batch_size=4, num_workers=0)
    
    # Model
    print("\nInitializing model...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=True).to(device)
    
    # Loss & optimizer
    criterion = DiceCELoss(num_classes=NUM_CLASSES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # Training
    num_epochs = 100
    best_val_loss = float('inf')
    
    print("\n" + "=" * 70)
    print(" STARTING TRAINING")
    print("=" * 70 + "\n")
    
    for epoch in range(num_epochs):
        print(f"\n{'='*70}")
        print(f" Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*70}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = val_epoch(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/gynsurg_dresden_best.pth")
            print(f"   ✅ NEW BEST MODEL SAVED (val_loss={val_loss:.4f})")
        else:
            print(f"   (best: {best_val_loss:.4f})")
    
    print(f"\n{'='*70}")
    print(f" TRAINING COMPLETE!")
    print(f" Best validation loss: {best_val_loss:.4f}")
    print(f" Model saved: models/gynsurg_dresden_best.pth")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
