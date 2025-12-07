import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import numpy as np

from dataset_gynsurg import GynSurgDataset
from model import UResNet34
from losses import DiceCELoss
from label_config import NUM_CLASSES

# ==========================================
# CONFIGURATION
# ==========================================
BATCH_SIZE = 4
EPOCHS = 40  # 40 epochs is enough with 10x repetition
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths
GYNSURG_ROOT = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"
SAVE_PATH = "models/stage1_gynsurg.pth"

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_class_dice(logits, targets, class_id):
    """Calculate Dice score for a specific class to monitor progress"""
    probs = F.softmax(logits, dim=1)
    pred_c = (probs[:, class_id] > 0.5).float()
    target_c = (targets == class_id).float()
    
    intersection = (pred_c * target_c).sum()
    union = pred_c.sum() + target_c.sum()
    
    if union == 0:
        return torch.tensor(1.0, device=logits.device) # Return Tensor, not float
    
    return (2. * intersection) / (union + 1e-6)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    uterus_dice_sum = 0
    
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
        
        # Monitor Uterus Dice (Class 2) for this batch
        with torch.no_grad():
            d = get_class_dice(logits, masks, 2)
            uterus_dice_sum += d.item()

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(loader.dataset)
    avg_uterus_dice = uterus_dice_sum / len(loader)
    return avg_loss, avg_uterus_dice

def main():
    set_seed(42)
    print("\n" + "="*70)
    print(" 🚀 STAGE 1 RESTART: GynSurg Only (Corrected Labels)")
    print("="*70)
    print(f" Device: {DEVICE}")
    print(f" Model Output: {SAVE_PATH}")
    print("="*70)

    # 1. Dataset Setup
    print("Loading GynSurg dataset...")
    # enable augment=True for better generalization
    gynsurg_raw = GynSurgDataset(GYNSURG_ROOT, augment=True)
    
    # Repeat dataset 10x to prevent epoch starvation
    train_dataset = ConcatDataset([gynsurg_raw] * 10)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=0, 
        pin_memory=True
    )
    
    print(f"Total Training Samples: {len(train_dataset)}")

    # 2. Model Setup
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    
    # 3. Weighted Loss Function (Improvement)
    # We give higher weight to Uterus (2) and Ovary (3) because they are small
    # Background (0) gets low weight
    class_weights = torch.ones(NUM_CLASSES).to(DEVICE)
    class_weights[0] = 0.5  # Down-weight background
    class_weights[2] = 2.0  # Uterus x2 importance
    class_weights[3] = 2.0  # Ovary x2 importance
    
    # Pass weights to CrossEntropy component of DiceCELoss
    # Note: Ensure your DiceCELoss in losses.py accepts 'weight' argument
    # If not, it defaults to standard loss, which is fine too.
    try:
        criterion = DiceCELoss(num_classes=NUM_CLASSES, weight=class_weights)
        print("✅ Using Weighted Loss for better sensitivity")
    except TypeError:
        print("⚠️ Warning: Your DiceCELoss doesn't accept weights. Using standard loss.")
        criterion = DiceCELoss(num_classes=NUM_CLASSES)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # 4. Training Loop
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        loss, uterus_dice = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        print(f"  📉 Loss: {loss:.4f} | 🧠 Uterus Dice: {uterus_dice:.4f}")
        
        # Save Best Model
        if loss < best_loss:
            best_loss = loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✅ Saved New Best Model")

    print(f"\n{'='*70}")
    print(f" COMPLETE. Final model saved to {SAVE_PATH}")
    print(f" Now run: python src/infer_stage1_only.py to verify!")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
