# src/dataset_combined.py
from torch.utils.data import ConcatDataset, DataLoader
from dataset_dsad import DSADDataset
from dataset_gynsurg import GynSurgDataset

def get_combined_loaders(batch_size=4, num_workers=0):
    """
    Create combined GynSurg + Dresden dataloaders
    """
    # Paths
    dsad_root = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset"
    gynsurg_root = r"D:\studies\MedHack\ureter_project\data\GynSurg_Anatomy_Dataset\GynSurg_Anatomy_Dataset"
    
    print("Loading datasets...")
    print("=" * 60)
    
    # Training datasets
    dsad_train = DSADDataset(dsad_root, split='train', augment=True)
    gynsurg_train = GynSurgDataset(gynsurg_root, augment=True)
    
    # Validation datasets
    dsad_val = DSADDataset(dsad_root, split='val', augment=False)
    # Note: GynSurg doesn't have explicit train/val split
    # Using Dresden val as validation set
    
    # Combine training sets
    train_dataset = ConcatDataset([dsad_train, gynsurg_train])
    val_dataset = dsad_val
    
    print(f"\nDataset sizes:")
    print(f"  Dresden train: {len(dsad_train)}")
    print(f"  GynSurg train: {len(gynsurg_train)}")
    print(f"  Combined train: {len(train_dataset)}")
    print(f"  Validation: {len(val_dataset)}")
    print("=" * 60)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader
