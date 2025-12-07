# src/check_gynsurg.py
import os

gynsurg_root = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"

print("Checking GynSurg structure...")
print(f"Root exists: {os.path.exists(gynsurg_root)}")

ganseg_dir = os.path.join(gynsurg_root, 'ganseg')
mask_dir = os.path.join(gynsurg_root, 'ganseg_mask')

print(f"\nganseg exists: {os.path.exists(ganseg_dir)}")
print(f"ganseg_mask exists: {os.path.exists(mask_dir)}")

if os.path.exists(ganseg_dir):
    cases = [d for d in os.listdir(ganseg_dir) if os.path.isdir(os.path.join(ganseg_dir, d))]
    print(f"\nCases in ganseg: {cases}")
    
    if cases:
        case1 = os.path.join(ganseg_dir, cases[0])
        videos = os.listdir(case1)
        print(f"Videos in {cases[0]}: {videos}")
        
        if videos:
            video1 = os.path.join(case1, videos[0])
            if os.path.isdir(video1):
                frames = len([f for f in os.listdir(video1) if f.endswith('.png')])
                print(f"Frames in {videos[0]}: {frames}")
