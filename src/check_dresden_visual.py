import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from dataset_dsad import DSADDataset
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
# Update this to your LOCAL PC path
dsad_root = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset" 

def check_visuals():
    # 1. Initialize dataset (without augmentation to see raw images)
    print(f"Loading dataset from: {dsad_root}")
    try:
        dataset = DSADDataset(dsad_root, split='train', augment=False)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return

    print(f"✅ Loaded dataset with {len(dataset)} samples.")
    
        # 2. Scan for class distribution and find Ureter
    start_idx = 14000  # START HERE
    scan_limit = min(len(dataset), 15000) # STOP HERE
    
    print(f"\n🔍 Scanning samples {start_idx} to {scan_limit} for Ureter (Class 9)...")
    
    found_ureter_idx = -1
    class_counts = {}
    
    for i in tqdm(range(start_idx, scan_limit)):
        npz_path = os.path.join(dataset.npz_dir, dataset.npz_files[i])
        try:
            data = np.load(npz_path)
            raw_mask = data['mask']
            uniques = np.unique(raw_mask)
            
            # Count classes
            for u in uniques:
                class_counts[u] = class_counts.get(u, 0) + 1
            
            # Check for Ureter (Class 9 in raw Dresden)
            if 9 in uniques: 
                if found_ureter_idx == -1:
                    found_ureter_idx = i 
                    # We continue scanning to get full stats
        except Exception as e:
            print(f"⚠️ Error reading {npz_path}: {e}")
            continue


    print("\n" + "="*50)
    print("📊 DATASET STATISTICS (First 1000 samples)")
    print("="*50)
    sorted_classes = sorted(class_counts.keys())
    print(f"Unique Raw Classes Found: {sorted_classes}")
    
    ureter_count = class_counts.get(9, 0)
    print(f"Samples containing Ureter (Class 9): {ureter_count}/{scan_limit}")
    
    if 9 not in sorted_classes:
        print("❌ CRITICAL WARNING: No Ureter (Class 9) found in the scanned samples!")
        print("   Maybe the class ID is different? Check the unique classes list above.")
    else:
        print(f"✅ Ureter found! First occurrence at index {found_ureter_idx}")

    # 3. Visualize the Ureter sample
    if found_ureter_idx != -1:
        idx = found_ureter_idx
        print(f"\n🎨 Visualizing sample {idx} ({dataset.npz_files[idx]})...")
        
        # Get the processed item (Tensor)
        img_tensor, mask_tensor = dataset[idx]
        
        # Convert back to numpy for display
        # (C, H, W) -> (H, W, C)
        img = img_tensor.permute(1, 2, 0).numpy()
        mask = mask_tensor.numpy()
        
        print(f"Unified Mask Values in this image: {np.unique(mask)}")
        # In unified map, Ureter should be Class 1
        
        # 4. Visualization Logic
        plt.figure(figsize=(18, 6))
        
        # Original Image
        plt.subplot(1, 3, 1)
        plt.imshow(img)
        plt.title(f"Original Image\n{dataset.npz_files[idx]}")
        plt.axis('off')
        
        # Mask (Colored)
        # Create an RGB visualization of the mask
        colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.float32)
        
        unique_ids = np.unique(mask)
        for cls_id in unique_ids:
            if cls_id == 0: continue # Skip background
            
            # Color Logic
            if cls_id == 1: 
                color = [0, 1, 0] # GREEN for Ureter (Unified ID 1)
                label = "Ureter"
            elif cls_id == 5:
                color = [0, 0, 1] # BLUE for Vessels
                label = "Vessels"
            elif cls_id == 7:
                color = [1, 1, 0] # YELLOW for Colon
                label = "Colon"
            else:
                color = [1, 0, 0] # RED for everything else
                label = f"Class {cls_id}"
            
            mask_region = (mask == cls_id)
            colored_mask[mask_region] = color
            
        plt.subplot(1, 3, 2)
        plt.imshow(colored_mask)
        plt.title(f"Unified Mask\n(Green=Ureter, Blue=Vessel, Yellow=Colon)")
        plt.axis('off')
        
        # Overlay
        plt.subplot(1, 3, 3)
        plt.imshow(img * 0.6 + colored_mask * 0.4)
        plt.title("Overlay")
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    check_visuals()
