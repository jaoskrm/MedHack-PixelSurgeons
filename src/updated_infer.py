import cv2
import torch
import numpy as np
from model import UResNet34
from label_config import COLOR_MAP, NUM_CLASSES
from tqdm import tqdm
from queue import Queue
from threading import Thread
import time

# ================= CONFIG =================
MODEL_PATH = "models/stage2_dresden_finetuned.pth"
VIDEO_IN = r"D:\studies\MedHack\ureter_project\data\shanmugam\raw_video\uterine_case1.mp4"
VIDEO_OUT = r"D:\studies\MedHack\ureter_project\data\shanmugam\output_turbo.mp4"

BATCH_SIZE = 16       # Higher batch size for 4080
USE_CLAHE = True      
USE_TTA = True        
CONF_THRESH = 0.30    
ALPHA = 0.4           
QUEUE_SIZE = 4        # Number of batches to buffer
# ==========================================

# Global CLAHE object (Create once)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

def preprocess_batch(frames):
    """CPU Intensive work: CLAHE + Resize + Normalize"""
    batch_tensors = []
    
    for img in frames:
        # 1. CLAHE
        if USE_CLAHE:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_clahe = clahe.apply(l)
            img = cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2BGR)
            
        # 2. Resize
        resized = cv2.resize(img, (960, 512))
        
        # 3. Normalize
        img_rgb = resized[:, :, ::-1].astype('float32') / 255.0
        
        batch_tensors.append(img_rgb)
        
        if USE_TTA:
            batch_tensors.append(cv2.flip(img_rgb, 1))
            
    # Stack into one numpy array (much faster to transfer to GPU later)
    return np.stack(batch_tensors)

def video_reader(cap, queue, pbar):
    """Thread 1: Read video and Preprocess"""
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frames.append(frame)
        
        if len(frames) == BATCH_SIZE:
            # Heavy lifting here (Preprocessing)
            preprocessed_np = preprocess_batch(frames)
            queue.put((frames, preprocessed_np)) # Put (Raw, TensorData)
            frames = []
            
    if len(frames) > 0:
        preprocessed_np = preprocess_batch(frames)
        queue.put((frames, preprocessed_np))
        
    queue.put(None) # Signal End

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load Model (Optimized)
    torch.backends.cudnn.benchmark = True # BOOST SPEED
    model = UResNet34(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    # Half precision (fp16) gives 2x speedup with minimal accuracy loss
    model.half() 
    
    cap = cv2.VideoCapture(VIDEO_IN)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))
    
    print(f"Turbo Processing {total_frames} frames (FP16 + Threading)...")
    
    # Threading Setup
    q = Queue(maxsize=QUEUE_SIZE)
    pbar = tqdm(total=total_frames)
    
    t = Thread(target=video_reader, args=(cap, q, pbar))
    t.start()
    
    while True:
        item = q.get()
        if item is None:
            break
            
        raw_frames, batch_np = item
        
        # Move to GPU
        # (Batch, H, W, 3) -> (Batch, 3, H, W)
        batch_t = torch.from_numpy(np.transpose(batch_np, (0, 3, 1, 2))).half().to(device) # FP16
        
        # Inference
        with torch.no_grad():
            logits = model(batch_t)
            probs = torch.nn.functional.softmax(logits, dim=1).float() # Cast back to float for math
            
        # Post-Process
        if USE_TTA:
            # (Batch*2, C, H, W) -> Merge
            probs_orig = probs[0::2]
            probs_flip = probs[1::2]
            probs_flip_back = torch.flip(probs_flip, dims=[2])
            final_probs = (probs_orig + probs_flip_back) / 2.0
        else:
            final_probs = probs
            
        # Thresholding
        max_vals, max_idxs = torch.max(final_probs, dim=1)
        pred_masks = torch.where(max_vals > CONF_THRESH, max_idxs, 0).cpu().numpy().astype(np.uint8)
        
        # Visualize & Write
        for i, mask in enumerate(pred_masks):
            # Optimize Resize: Use OpenCV (CPU)
            resized_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            overlay = raw_frames[i].copy()
            
            # Fast Overlay (Vectorized)
            # Find which pixels need coloring
            for cid, color in COLOR_MAP.items():
                if cid == 0: continue
                overlay[resized_mask == cid] = color
                
            blended = cv2.addWeighted(overlay, ALPHA, raw_frames[i], 1 - ALPHA, 0)
            out.write(blended)
            
        pbar.update(len(raw_frames))
        
    t.join()
    out.release()
    pbar.close()
    print(f"\n✅ Saved: {VIDEO_OUT}")

if __name__ == "__main__":
    main()
