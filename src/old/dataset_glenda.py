# src/dataset_glenda.py
import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools import mask as coco_mask
from label_config import GLENDA_CATEGORY_MAP

class GLENDADataset(Dataset):
    def __init__(self, root_dir, transform=None, target_size=(960, 540)):
        self.root_dir = root_dir
        self.transform = transform
        self.target_size = target_size
        
        coco_path = os.path.join(root_dir, 'coco.json')
        with open(coco_path, 'r') as f:
            self.coco_data = json.load(f)
        
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.cat_id_to_name = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        
        self.annotations = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append(ann)
        
        self.image_ids = list(self.images.keys())
        print(f"GLENDA: Found {len(self.image_ids)} images")
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        
        img_path = os.path.join(self.root_dir, 'frames', img_info['file_name'])
        image = cv2.imread(img_path)[:, :, ::-1]
        
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if img_id in self.annotations:
            for ann in self.annotations[img_id]:
                cat_name = self.cat_id_to_name.get(ann['category_id'], 'background')
                unified_id = GLENDA_CATEGORY_MAP.get(cat_name, 14)
                
                if 'segmentation' in ann and unified_id != 0:
                    if isinstance(ann['segmentation'], dict):
                        binary_mask = coco_mask.decode(ann['segmentation'])
                    else:
                        from pycocotools import mask as maskUtils
                        rles = maskUtils.frPyObjects(ann['segmentation'], h, w)
                        binary_mask = maskUtils.decode(rles)
                        if len(binary_mask.shape) > 2:
                            binary_mask = binary_mask.max(axis=2)
                    
                    mask[binary_mask > 0] = unified_id
        
        # Resize
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        
        image = image.astype('float32') / 255.0
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']
        
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image), torch.from_numpy(mask).long()