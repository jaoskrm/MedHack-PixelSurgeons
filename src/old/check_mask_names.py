# src/check_mask_names.py
import os

gynsurg_root = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"
mask_dir = os.path.join(gynsurg_root, 'ganseg_mask')

# Check GANSEG_01/0.mp4_
sample_mask_folder = os.path.join(mask_dir, 'GANSEG_01', '0.mp4_')

if os.path.exists(sample_mask_folder):
    mask_files = sorted([f for f in os.listdir(sample_mask_folder) if f.endswith('.png')])
    print(f"Sample mask folder: {sample_mask_folder}")
    print(f"Number of mask files: {len(mask_files)}")
    print(f"\nFirst 5 mask filenames:")
    for f in mask_files[:5]:
        print(f"  {f}")

# Check corresponding image folder
ganseg_dir = os.path.join(gynsurg_root, 'ganseg')
sample_img_folder = os.path.join(ganseg_dir, 'GANSEG_01', '0.mp4_')

if os.path.exists(sample_img_folder):
    img_files = sorted([f for f in os.listdir(sample_img_folder) if f.endswith('.png')])
    print(f"\nSample image folder: {sample_img_folder}")
    print(f"Number of image files: {len(img_files)}")
    print(f"\nFirst 5 image filenames:")
    for f in img_files[:5]:
        print(f"  {f}")
