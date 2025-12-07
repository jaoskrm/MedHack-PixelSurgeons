import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model import UResNet34
from label_config import NUM_CLASSES

# ================= CONFIG =================
# 1. Path to your trained model
MODEL_PATH = "models/stage2_dresden_finetuned.pth"

# 2. Path to the NPZ file (UPDATED based on your screenshot)
NPZ_PATH = r"D:\studies\MedHack\ureter_project\data\Dresden Dataset\npz\test\ureter_26_10.npz"

# 3. Output folder
OUT_DIR = "debug_known_output"
os.makedirs(OUT_DIR, exist_ok=True)
# ==========================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- 1. LOAD MODEL ---
    print(f"Loading model from {MODEL_PATH}...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ Model loaded!")
    except FileNotFoundError:
        print("❌ Model file not found.")
        return
    model.to(device)
    model.eval()

    # --- 2. LOAD IMAGE (NPZ) ---
    print(f"Loading image from {NPZ_PATH}...")
    try:
        data = np.load(NPZ_PATH)
        print(f"Keys in NPZ: {list(data.keys())}") # Debug print
        
        image = data['image'] # RGB (512, 512, 3)
        
        if 'mask' in data:
            mask_gt = data['mask']
        elif 'label' in data:
            mask_gt = data['label']
        else:
            print("❌ No 'mask' or 'label' key found!")
            return
            
    except Exception as e:
        print(f"❌ Error loading NPZ: {e}")
        return

    # --- 3. PREPROCESS ---
    img_resized = cv2.resize(image, (960, 512))
    img_tensor = img_resized.astype('float32') / 255.0
    img_tensor = np.transpose(img_tensor, (2, 0, 1)) 
    img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).float().to(device)

    # --- 4. INFERENCE ---
    print("Running inference...")
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy()

    # --- 5. VISUALIZE ---
    print("Generating visualizations...")
    pred_mask_512 = cv2.resize(pred_mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    
    # Extract Ureter Probability Map (Class 1)
    prob_map_ureter = probs[0, 1].cpu().numpy()
    prob_map_ureter = cv2.resize(prob_map_ureter, (512, 512))

    # Check if this image actually HAS a ureter in GT
    # Ureter is class 9 in raw Dresden
    has_ureter = 9 in mask_gt
    print(f"Does this image have a GT Ureter? {'YES' if has_ureter else 'NO'}")

    plt.figure(figsize=(15, 10))

    # A. Original
    plt.subplot(2, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis('off')

    # B. Ground Truth (Green=Ureter)
    gt_viz = np.zeros_like(image)
    if has_ureter:
        gt_viz[mask_gt == 9] = [0, 255, 0] 
        gt_title = "Ground Truth (Green=Ureter)"
    else:
        gt_title = "Ground Truth (No Ureter present)"
    plt.subplot(2, 2, 2)
    plt.imshow(gt_viz)
    plt.title(gt_title)
    plt.axis('off')

    # C. Prediction (Green=Ureter)
    pred_viz = np.zeros_like(image)
    pred_viz[pred_mask_512 == 1] = [0, 255, 0] 
    plt.subplot(2, 2, 3)
    plt.imshow(pred_viz)
    plt.title("Model Prediction")
    plt.axis('off')

    # D. Heatmap
    plt.subplot(2, 2, 4)
    # Auto-scale color to see ANY activity
    plt.imshow(prob_map_ureter, cmap='jet') 
    plt.colorbar(label='Probability')
    plt.title("Ureter Probability Heatmap")
    plt.axis('off')

    save_path = f"{OUT_DIR}/debug_result_03_02.png"
    plt.savefig(save_path)
    print(f"\n✅ Saved debug image to: {save_path}")
    plt.show()

if __name__ == "__main__":
    main()
