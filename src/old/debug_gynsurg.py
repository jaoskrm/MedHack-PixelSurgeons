# src/debug_gynsurg.py
import os

gynsurg_root = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"

ganseg_dir = os.path.join(gynsurg_root, 'ganseg')
mask_dir = os.path.join(gynsurg_root, 'ganseg_mask')

samples = []

for case in sorted(os.listdir(ganseg_dir)):
    case_path = os.path.join(ganseg_dir, case)
    if not os.path.isdir(case_path):
        continue
    
    print(f"\nCase: {case}")
    
    for video_folder in sorted(os.listdir(case_path)):
        video_path = os.path.join(case_path, video_folder)
        mask_video_path = os.path.join(mask_dir, case, video_folder)
        
        print(f"  Video: {video_folder}")
        print(f"    Image path exists: {os.path.exists(video_path)}")
        print(f"    Mask path exists: {os.path.exists(mask_video_path)}")
        
        if not os.path.isdir(video_path):
            print(f"    ⚠️ Image path is not a directory")
            continue
            
        if not os.path.isdir(mask_video_path):
            print(f"    ⚠️ Mask path is not a directory")
            continue
        
        frames = sorted([f for f in os.listdir(video_path) if f.endswith('.png')])
        print(f"    Frames found: {len(frames)}")
        
        if frames:
            # Check first frame
            sample_frame = frames[0]
            img_file = os.path.join(video_path, sample_frame)
            mask_file = os.path.join(mask_video_path, sample_frame)
            
            print(f"    Sample frame: {sample_frame}")
            print(f"      Image exists: {os.path.exists(img_file)}")
            print(f"      Mask exists: {os.path.exists(mask_file)}")
            
            if os.path.exists(mask_file):
                samples.append((img_file, mask_file))

print(f"\n{'='*60}")
print(f"Total valid samples found: {len(samples)}")
