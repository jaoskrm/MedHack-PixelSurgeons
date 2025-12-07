import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model import UResNet34
from label_config import NUM_CLASSES

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load Stage 1 Model (GynSurg Only)
    print("Loading Stage 1 model...")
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

    # Video Path
    video_in = r"D:\studies\MedHack\ureter_project\data\shanmugam\raw_video\uterine_case1.mp4"
    
    # Output Directory
    out_dir = "debug_stage1_output"
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_in)
    
    # Pick a frame where anatomy is clearly visible
    # Try frame 500, 1000, or 2000 if the video starts dark
    target_frame = 1500 
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        return

    print(f"Processing frame {target_frame}...")

    # Preprocess
    h, w = frame.shape[:2]
    resized = cv2.resize(frame, (960, 512))
    img_rgb = resized[:, :, ::-1].astype('float32') / 255.0
    img_t = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        logits = model(img_t)
        probs = torch.nn.functional.softmax(logits, dim=1)
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

    # --- SAVE VISUALIZATIONS ---

    # 1. Original
    cv2.imwrite(f"{out_dir}/original_frame.jpg", frame)

    # 2. Prediction Mask
    viz_mask = (pred_mask * (255 // NUM_CLASSES)).astype(np.uint8)
    viz_mask = cv2.resize(viz_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"{out_dir}/prediction_mask.png", viz_mask)

    # 3. Probability Heatmaps (GynSurg Classes Only)
    # 2=Uterus, 3=Ovary, 4=Fallopian Tube
    classes_to_check = {
        2: "Uterus",
        3: "Ovary",
        4: "Fallopian_Tube"
    }

    for class_id, class_name in classes_to_check.items():
        prob_map = probs[0, class_id].cpu().numpy()
        prob_map = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
        
        plt.figure(figsize=(10, 6))
        plt.imshow(prob_map, cmap='jet', vmin=0, vmax=1.0)
        plt.colorbar(label='Probability')
        plt.title(f"{class_name} Probability (Stage 1 Model)")
        plt.axis('off')
        plt.savefig(f"{out_dir}/prob_{class_name}.png", bbox_inches='tight')
        plt.close()
        print(f"Saved heatmap for {class_name}")

    print(f"\n✅ Debug complete. Check '{out_dir}' folder.")

if __name__ == "__main__":
    main()
