# src/dataset_gynsurg.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random
from label_config import GYNSURG_TO_UNIFIED

class GynSurgDataset(Dataset):
    """GynSurg Anatomy Dataset"""
    
    def __init__(self, root_dir, augment=False, target_size=(960, 512)):
        self.root_dir = root_dir
        self.augment = augment
        self.target_size = target_size
        self.samples = []
        
        ganseg_dir = os.path.join(root_dir, 'ganseg')
        mask_dir = os.path.join(root_dir, 'ganseg_mask')
        
        for case in sorted(os.listdir(ganseg_dir)):
            case_path = os.path.join(ganseg_dir, case)
            if not os.path.isdir(case_path):
                continue
            
            for video_folder in sorted(os.listdir(case_path)):
                video_path = os.path.join(case_path, video_folder)
                mask_video_path = os.path.join(mask_dir, case, video_folder)
                
                if not os.path.isdir(video_path) or not os.path.isdir(mask_video_path):
                    continue
                
                frames = sorted([f for f in os.listdir(video_path) if f.endswith('.png')])
                
                for frame in frames:
                    img_file = os.path.join(video_path, frame)
                    mask_name = frame.replace('.png', '_mask.png')
                    mask_file = os.path.join(mask_video_path, mask_name)
                    
                    if os.path.exists(mask_file):
                        self.samples.append((img_file, mask_file))
        
        print(f"GynSurg: Found {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def augment_pair(self, image, mask):
        from PIL import Image
        
        image_pil = Image.fromarray((image * 255).astype(np.uint8))
        mask_pil = Image.fromarray(mask.astype(np.uint8))
        
        if random.random() > 0.5:
            image_pil = TF.hflip(image_pil)
            mask_pil = TF.hflip(mask_pil)
        
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image_pil = TF.rotate(image_pil, angle)
            mask_pil = TF.rotate(mask_pil, angle, fill=0)
        
        if random.random() > 0.5:
            image_pil = TF.adjust_brightness(image_pil, random.uniform(0.8, 1.2))
            image_pil = TF.adjust_contrast(image_pil, random.uniform(0.8, 1.2))
        
        image = np.array(image_pil).astype('float32') / 255.0
        mask = np.array(mask_pil)
        
        return image, mask
    
    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        
        image = cv2.imread(img_path)
        if image is None:
            return self.__getitem__((idx + 1) % len(self))
        image = image[:, :, ::-1]  # BGR->RGB
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return self.__getitem__((idx + 1) % len(self))
        
        # Remap to unified classes
        unified_mask = np.zeros_like(mask, dtype=np.uint8)
        for gyn_id, unified_id in GYNSURG_TO_UNIFIED.items():
            unified_mask[mask == gyn_id] = unified_id
        
        # Resize
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        unified_mask = cv2.resize(unified_mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        # Normalize
        image = image.astype('float32') / 255.0
        
        # Augment
        if self.augment:
            image, unified_mask = self.augment_pair(image, unified_mask)
        
        # To tensor
        image = np.transpose(image, (2, 0, 1))
        
        return torch.from_numpy(image).float(), torch.from_numpy(unified_mask).long()
