import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model import UResNet34
from label_config import NUM_CLASSES

# ================= CONFIG =================
# Path to your NEW joint model
MODEL_PATH = "models/joint_ureter_model.pth" 

# Video Path
VIDEO_PATH = r"D:\studies\MedHack\ureter_project\data\shanmugam\raw_video\uterine_case1.mp4"

# Frame to analyze (Pick one where the ureter should be visible)
FRAME_NUM = 23000

# Output Folder
OUT_DIR = "debug_joint_output"

# IMPORTANT: Keep True to match your inference pipeline
USE_CLAHE = True 
# ==========================================

def apply_clahe_color(image):
    """Apply CLAHE to L channel of LAB color space"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load Model
    print(f"Loading Joint Model from {MODEL_PATH}...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ Model loaded successfully!")
    except FileNotFoundError:
        print(f"❌ Error: Model file not found at {MODEL_PATH}")
        return

    model.to(device)
    model.eval()

    # 2. Read Video Frame
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUM)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"❌ Error: Could not read frame {FRAME_NUM}")
        return
    
    original_h, original_w = frame.shape[:2]
    print(f"Processing Frame {FRAME_NUM}...")

    # 3. Preprocessing (MUST match training/inference)
    input_img = frame.copy()
    
    # A. Apply CLAHE (Crucial for Shanmugam video)
    if USE_CLAHE:
        input_img = apply_clahe_color(input_img)
        cv2.imwrite(f"{OUT_DIR}/01_input_clahe.jpg", input_img)
    else:
        cv2.imwrite(f"{OUT_DIR}/01_input_raw.jpg", input_img)

    # B. Resize & Normalize
    resized = cv2.resize(input_img, (960, 512))
    img_rgb = resized[:, :, ::-1].astype('float32') / 255.0
    img_t = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0).to(device)

    # 4. Inference
    with torch.no_grad():
        logits = model(img_t)
        probs = torch.nn.functional.softmax(logits, dim=1) # (1, C, H, W)
        
        # Get hard prediction (argmax)
        pred_mask_small = torch.argmax(probs, dim=1)[0].cpu().numpy().astype(np.uint8)

    # 5. Visualizations
    
    # --- A. Probability Heatmaps (The most useful part) ---
    # We care about Class 9 (Ureter) and Class 2 (Uterus)
    classes_to_plot = {
        9: "Ureter_CRITICAL",
        2: "Uterus_Context"
    }

    print("Generating heatmaps...")
    for cls_id, cls_name in classes_to_plot.items():
        # Extract probability channel
        prob_map = probs[0, cls_id].cpu().numpy()
        
        # Resize back to original video size for viewing
        prob_map_full = cv2.resize(prob_map, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.imshow(prob_map_full, cmap='jet', vmin=0.0, vmax=1.0)
        plt.colorbar(label='Confidence')
        plt.title(f"{cls_name} Probability (Frame {FRAME_NUM})")
        plt.axis('off')
        
        save_path = f"{OUT_DIR}/03_prob_{cls_name}.png"
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"  -> Saved {save_path}")

    # --- B. Overlay Mask ---
    # Resize mask to original size
    pred_mask_full = cv2.resize(pred_mask_small, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    
    overlay = frame.copy()
    
    # Draw Ureter (Class 9) in GREEN
    overlay[pred_mask_full == 9] = [0, 255, 0] 
    
    # Draw Uterus (Class 2) in BLUE (Low opacity just for context)
    # We use a weighted add for uterus so it doesn't block the view
    uterus_mask = (pred_mask_full == 2).astype(np.uint8) * 255
    # Create blue overlay
    blue_layer = frame.copy()
    blue_layer[pred_mask_full == 2] = [255, 0, 0]
    
    # Blend: 70% Original, 30% Overlay
    final_viz = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Add Text
    cv2.putText(final_viz, f"Joint Model - Frame {FRAME_NUM}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    cv2.imwrite(f"{OUT_DIR}/02_overlay_result.jpg", final_viz)
    print(f"  -> Saved {OUT_DIR}/02_overlay_result.jpg")

    print(f"\n✅ Analysis Complete. Open '{OUT_DIR}' to see if the Ureter is detected.")

if __name__ == "__main__":
    main()
