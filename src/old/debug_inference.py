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

    # Load Stage 2 Model
    print("Loading model...")
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False)
    
    # Make sure this matches your best saved model path
    model_path = "models/stage2_dresden_finetuned.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Video Path
    video_in = r"D:\studies\MedHack\ureter_project\data\shanmugam\raw_video\uterine_case1.mp4"
    
    # Output Directory for Debug Images
    out_dir = "debug_output"
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_in)
    
    # Skip to a frame that definitely has anatomy (e.g., frame 1000)
    # You can change this number to find a good view
    target_frame = 500 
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
        probs = torch.nn.functional.softmax(logits, dim=1) # Convert to probabilities (0.0 to 1.0)
        
        # Get raw prediction (Argmax)
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

    # --- SAVE VISUALIZATIONS ---

    # 1. Save Original Frame
    cv2.imwrite(f"{out_dir}/original_frame.jpg", frame)

    # 2. Save Argmax Prediction (What you saw in the video)
    # Scale up for visibility (class 1 becomes pixel value 20, etc.)
    viz_mask = (pred_mask * (255 // NUM_CLASSES)).astype(np.uint8)
    viz_mask = cv2.resize(viz_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"{out_dir}/prediction_mask.png", viz_mask)

    # 3. Save PROBABILITY HEATMAPS for Critical Classes
    # We want to see if the model is "unsure" but seeing something.
    
    classes_to_check = {
        1: "Ureter",
        2: "Uterus",
        3: "Ovary",
        4: "Fallopian_Tube",
        5: "Vessels"
    }

    for class_id, class_name in classes_to_check.items():
        # Get probability map for this specific class
        prob_map = probs[0, class_id].cpu().numpy()
        
        # Resize back to original
        prob_map = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Save as heatmap (Blue = Low prob, Red = High prob)
        plt.figure(figsize=(10, 6))
        plt.imshow(prob_map, cmap='jet', vmin=0, vmax=1.0)
        plt.colorbar(label='Probability')
        plt.title(f"{class_name} Probability (Frame {target_frame})")
        plt.axis('off')
        plt.savefig(f"{out_dir}/prob_{class_name}.png", bbox_inches='tight')
        plt.close()
        
        print(f"Saved heatmap for {class_name}")

    print(f"\n✅ Debug complete. Check the '{out_dir}' folder.")

if __name__ == "__main__":
    main()
