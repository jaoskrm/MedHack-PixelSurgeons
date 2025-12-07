# src/scan_all_values.py
import cv2
import numpy as np
import os
from tqdm import tqdm

root_dir = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset\ganseg_mask"
all_values = set()

files = []
for root, dirs, filenames in os.walk(root_dir):
    for f in filenames:
        if f.endswith('.png'):
            files.append(os.path.join(root, f))

print(f"Scanning {len(files)} masks...")

# Check first 500 masks (should be enough)
for f in tqdm(files[:500]):
    mask = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if mask is not None:
        uniques = np.unique(mask)
        all_values.update(uniques)

print(f"\n✅ All unique pixel values found: {sorted(list(all_values))}")
