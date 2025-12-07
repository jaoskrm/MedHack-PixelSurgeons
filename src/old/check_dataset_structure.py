# src/check_dataset_structure.py
import os
import json

dsad_root = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset"

print("Checking Dresden Dataset structure...")
print("=" * 60)

# Check annotations folder
ann_dir = os.path.join(dsad_root, 'annotations')
if os.path.exists(ann_dir):
    print("\nAnnotations folder contents:")
    for f in os.listdir(ann_dir):
        print(f"  - {f}")
        if f.endswith('.json'):
            with open(os.path.join(ann_dir, f)) as jf:
                data = json.load(jf)
                print(f"    Keys: {list(data.keys())}")
                if 'categories' in data:
                    print(f"    Categories: {[c['name'] for c in data['categories'][:5]]}")

# Check npz folder
npz_dir = os.path.join(dsad_root, 'npz', 'train')
if os.path.exists(npz_dir):
    print(f"\nNPZ folder exists with {len(os.listdir(npz_dir))} files")
    # Sample one NPZ file
    import numpy as np
    npz_files = [f for f in os.listdir(npz_dir) if f.endswith('.npz')]
    if npz_files:
        sample = np.load(os.path.join(npz_dir, npz_files[0]))
        print(f"  Sample NPZ keys: {list(sample.keys())}")
        for key in sample.keys():
            print(f"    {key}: shape={sample[key].shape}, dtype={sample[key].dtype}, unique values={len(np.unique(sample[key]))}")

# Check labels folder
labels_dir = os.path.join(dsad_root, 'labels', 'train')
if os.path.exists(labels_dir):
    print(f"\nLabels folder exists with {len(os.listdir(labels_dir))} files")
    label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
    if label_files:
        print(f"  Sample label file ({label_files[0]}):")
        with open(os.path.join(labels_dir, label_files[0])) as f:
            print(f"    {f.read()[:200]}")
