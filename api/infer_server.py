import io
import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import tempfile
import os

from models.system import ActionRecognitionSystem
from data.transforms import get_transforms

app = FastAPI(title="Action Recognition API")

# Global model
model = None
device = 'cpu'
transform = None

@app.on_event("startup")
async def startup_event():
    global model, device, transform
    # Prioritize MPS for M2
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    print(f"Loading model on {device}...")
    
    # Load model structure
    model = ActionRecognitionSystem(num_classes=101, pretrained_backbone=False) # False for speed if testing without weights
    # In prod, load_state_dict here
    
    model.to(device)
    model.eval()
    
    transform = get_transforms('val')
    print("Model loaded.")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
        
    try:
        # Process video
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
             return JSONResponse({"error": "Could not open video"}, status_code=400)
             
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Ensure we have enough frames or handle short videos
        if total_frames < 16:
             indices = np.pad(np.arange(total_frames), (0, 16 - total_frames), mode='edge')
        else:
             indices = np.linspace(0, total_frames-1, 16).astype(int)
        
        frames_list = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_list.append(frame)
            else:
                 frames_list.append(np.zeros((224, 224, 3), dtype=np.uint8))
        cap.release()

        frames = np.stack(frames_list)
        
        frames = np.stack(frames_list)
        
        # Preprocess
        tensor = torch.from_numpy(frames) # T, H, W, C
        
        # Apply transforms
        if transform:
            tensor = transform(tensor)
            
        tensor = tensor.unsqueeze(0).to(device) # B, C, T, H, W
        
        # Inference
        with torch.no_grad():
            curr_logits, next_logits = model(tensor)
            
        curr_probs = torch.softmax(curr_logits, dim=1)
        next_probs = torch.softmax(next_logits, dim=1)
        
        # Get top-k
        topk_curr = torch.topk(curr_probs, k=5)
        topk_next = torch.topk(next_probs, k=3)
        
        results = {
            "current_action": [
                {"class": int(idx), "score": float(score)} 
                for score, idx in zip(topk_curr.values[0], topk_curr.indices[0])
            ],
            "next_action": [
                {"class": int(idx), "score": float(score)} 
                for score, idx in zip(topk_next.values[0], topk_next.indices[0])
            ]
        }
        
        return JSONResponse(results)
        
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
        
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
