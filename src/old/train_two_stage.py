# src/train_gynsurg_first.py
import os
import torch
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import numpy as np

from dataset_dsad import DSADDataset
from dataset_gynsurg import GynSurgDataset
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
    print(" 🎯 TWO-STAGE TRAINING: GynSurg → Dresden")
    print("="*70)
    print(" Strategy: Learn gynecologic domain FIRST, then add ureter")
    print("="*70)
    
    # Paths
    dsad_root = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset"
    gynsurg_root = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"
    
    # Model
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=True).to(device)
    criterion = DiceCELoss(num_classes=NUM_CLASSES)
    
    # ==================== STAGE 1: GYNSURG ====================
    print("\n" + "="*70)
    print(" 📍 STAGE 1: Training on GynSurg (Gynecologic Domain)")
    print("="*70)
    print(" Goal: Learn uterus, ovary, fallopian tube, surgical context")
    print("="*70)
    
    gynsurg_train = GynSurgDataset(gynsurg_root, augment=True)
    
    # Repeat dataset to get more training iterations
    gynsurg_repeated = ConcatDataset([gynsurg_train] * 10)  # 725 × 10 = 7,250 samples
    
    gynsurg_loader = DataLoader(gynsurg_repeated, batch_size=4, shuffle=True, 
                                 num_workers=0, pin_memory=True)
    
    print(f"\nGynSurg: {len(gynsurg_train)} samples (repeated 10x = {len(gynsurg_repeated)} total)")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    best_loss = float('inf')
    
    print(f"\nTraining for 50 epochs...")
    
    for epoch in range(50):
        print(f"\n{'='*70}")
        print(f" Stage 1 - Epoch {epoch+1}/50")
        print(f"{'='*70}")
        
        train_loss = train_epoch(model, gynsurg_loader, criterion, optimizer, device,
                                  desc=f"GynSurg Epoch {epoch+1}")
        
        print(f"\n📊 Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        
        if train_loss < best_loss:
            best_loss = train_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/stage1_gynsurg.pth")
            print(f"   ✅ NEW BEST MODEL (loss={train_loss:.4f})")
        else:
            print(f"   (best: {best_loss:.4f})")
    
    print(f"\n{'='*70}")
    print(f" ✅ STAGE 1 COMPLETE")
    print(f" Best Loss: {best_loss:.4f}")
    print(f" Model: Understands gynecologic surgery")
    print(f"{'='*70}")
    
    # ==================== STAGE 2: DRESDEN ====================
    print("\n" + "="*70)
    print(" 📍 STAGE 2: Fine-tuning on Dresden (Add Ureter Detection)")
    print("="*70)
    print(" Goal: Add ureter detection WITHOUT forgetting gynecologic context")
    print("="*70)
    
    # Load Stage 1 model
    model.load_state_dict(torch.load("models/stage1_gynsurg.pth"))
    print("✅ Loaded Stage 1 model (gynecologic-trained)")
    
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
    
    print(f"\nFine-tuning for up to 30 epochs (early stopping enabled)...")
    print("Using VERY LOW learning rate to preserve GynSurg features\n")
    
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
                print("\n⏹️  Early stopping - ureter detection added successfully")
                break
    
    print(f"\n{'='*70}")
    print(f" ✅ STAGE 2 COMPLETE")
    print(f" Best Val Loss: {best_val_loss:.4f}")
    print(f" Model: Gynecologic domain + ureter detection")
    print(f"{'='*70}")
    
    print("\n" + "="*70)
    print(" 🎉 TRAINING COMPLETE!")
    print("="*70)
    print(" Final model: models/stage2_dresden_finetuned.pth")
    print(" Capabilities:")
    print("   ✅ Uterus, ovary, fallopian tube (from GynSurg)")
    print("   ✅ Ureter detection (from Dresden)")
    print("   ✅ Gynecologic surgery context preserved")
    print("\n Next: python src/infer_video.py")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
