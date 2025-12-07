# src/dataset_dsad.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random
import cv2
from label_config import DSAD_TO_UNIFIED

class DSADDataset(Dataset):
    """Dresden Surgical Anatomy Dataset - NPZ format"""
    
    def __init__(self, root_dir, split='train', augment=False, target_size=(960, 512)):
        self.root_dir = root_dir
        self.split = split
        self.augment = augment
        self.target_size = target_size
        
        self.npz_dir = os.path.join(root_dir, 'npz', split)
        self.npz_files = sorted([f for f in os.listdir(self.npz_dir) 
                                 if f.endswith('.npz')])
        
        print(f"DSAD {split}: Found {len(self.npz_files)} samples")
        
    def __len__(self):
        return len(self.npz_files)
    
    def augment_pair(self, image, mask):
        """Apply augmentations to both image and mask"""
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
        npz_path = os.path.join(self.npz_dir, self.npz_files[idx])
        
        try:
            data = np.load(npz_path)
            image = data['image']  # (512, 512, 3)
            mask = data['mask']    # (512, 512) with Dresden class IDs
        except Exception as e:
            print(f"Error loading {npz_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
        
        # Remap Dresden classes to unified classes
        unified_mask = np.zeros_like(mask, dtype=np.uint8)
        for dsad_id, unified_id in DSAD_TO_UNIFIED.items():
            unified_mask[mask == dsad_id] = unified_id
        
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
