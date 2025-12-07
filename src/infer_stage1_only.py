import cv2
import torch
import numpy as np
from model import UResNet34
from label_config import COLOR_MAP, NUM_CLASSES

def overlay_mask(image, mask, alpha=0.5):
    """Create color overlay"""
    overlay = image.copy()
    for class_id, color in COLOR_MAP.items():
        if class_id == 0:
            continue
        overlay[mask == class_id] = color
    return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load STAGE 1 model (GynSurg Only)
    print("Loading Stage 1 (GynSurg-only) model...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False)
    
    # POINTING TO STAGE 1 MODEL
    model_path = "models/stage1_gynsurg.pth"
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Loaded: {model_path}")
    except FileNotFoundError:
        print(f"❌ Error: Could not find {model_path}")
        return

    model.to(device)
    model.eval()
    
    # Video paths
    video_in = r"D:\studies\MedHack\ureter_project\data\shanmugam\raw_video\uterine_case1.mp4"
    video_out = r"D:\studies\MedHack\ureter_project\data\shanmugam\output_stage1_check.mp4"
    
    cap = cv2.VideoCapture(video_in)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_out, fourcc, fps, (w, h))
    
    print(f"Processing: {w}x{h} @ {fps} fps")
    print("Checking for Uterus (Blue) and Ovary (Orange)...")
    print("(Note: Ureter (Green) will NOT be detected by this model)")
    
    frame_count = 0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Preprocess
            resized = cv2.resize(frame, (960, 512))
            img_rgb = resized[:, :, ::-1].astype('float32') / 255.0
            img_t = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0).to(device)
            
            # Predict
            logits = model(img_t)
            pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
            
            # Resize back
            pred_mask_full = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # Overlay
            blended = overlay_mask(frame, pred_mask_full, alpha=0.4)
            
            out.write(blended)
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")
    
    cap.release()
    out.release()
    print(f"\n✅ Saved: {video_out}")

if __name__ == "__main__":
    main()
