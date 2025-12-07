# src/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from label_config import NUM_CLASSES

class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy Loss"""
    
    def __init__(self, num_classes=NUM_CLASSES, smooth=1.0, ce_weight=0.3, dice_weight=0.7):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss()
    
    def forward(self, logits, targets):
        # Cross-entropy
        ce_loss = self.ce(logits, targets)
        
        # Dice
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        
        dice_scores = []
        for c in range(self.num_classes):
            pred_c = probs[:, c]
            target_c = targets_one_hot[:, c]
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)
        
        dice_loss = 1 - torch.mean(torch.stack(dice_scores))
        
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss
