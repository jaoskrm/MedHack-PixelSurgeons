# src/run_stage2_only.py
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from dataset_dsad import DSADDataset
from model import UResNet34
from losses import DiceCELoss
from label_config import NUM_CLASSES

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_epoch(model, loader, criterion, optimizer, device, desc="Training"):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=desc)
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
    
    print("\n" + "="*70)
    print(" ⏩ SKIPPING TO STAGE 2: Dresden Fine-tuning")
    print("="*70)
    
    # Paths
    dsad_root = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset"
    
    # Model
    print("Loading Stage 1 model (GynSurg trained)...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False) # False because we load weights
    
    # Load the model you just trained (check the path matches your saved file)
    model.load_state_dict(torch.load("models/stage1_gynsurg.pth"))
    model.to(device)
    print("✅ Model loaded successfully!")
    
    criterion = DiceCELoss(num_classes=NUM_CLASSES)
    
    # ==================== STAGE 2: DRESDEN ====================
    print("\n" + "="*70)
    print(" 📍 STAGE 2: Fine-tuning on Dresden (Add Ureter Detection)")
    print("="*70)
    
    dsad_train = DSADDataset(dsad_root, split='train', augment=True)
    dsad_val = DSADDataset(dsad_root, split='val', augment=False)
    
    train_loader = DataLoader(dsad_train, batch_size=4, shuffle=True,
                               num_workers=0, pin_memory=True)
    val_loader = DataLoader(dsad_val, batch_size=4, shuffle=False,
                             num_workers=0, pin_memory=True)
    
    # LOWER learning rate to preserve gynecologic features
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    best_val_loss = float('inf')
    patience = 0
    
    print(f"\nFine-tuning for up to 30 epochs...")
    
    for epoch in range(30):
        print(f"\n{'='*70}")
        print(f" Stage 2 - Epoch {epoch+1}/30")
        print(f"{'='*70}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device,
                                  desc=f"Dresden Fine-tune {epoch+1}")
        val_loss = val_epoch(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        print(f"\n📊 Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/stage2_dresden_finetuned.pth")
            print(f"   ✅ NEW BEST MODEL (val_loss={val_loss:.4f})")
            patience = 0
        else:
            patience += 1
            print(f"   (best: {best_val_loss:.4f}, patience: {patience}/10)")
            
            if patience >= 10:
                print("\n⏹️  Early stopping")
                break
    
    print(f"\n{'='*70}")
    print(f" 🎉 TRAINING COMPLETE!")
    print(f" Final model: models/stage2_dresden_finetuned.pth")
    print("="*70)

if __name__ == "__main__":
    main()
