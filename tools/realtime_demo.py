import cv2
import torch
import numpy as np
from ultralytics import YOLO
from collections import deque
import time

# Import our system
# Adjust path if running from root
import sys
import os
sys.path.append(os.getcwd())

from models.system import ActionRecognitionSystem
from data.transforms import get_transforms

def main():
    print("Initializing Real-time Demo...")
    
    # 1. Device Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. Load Action Model (R3D)
    print("Loading Action Recognition Model...")
    # Using 6 classes to match the dummy training checkpoint
    action_model = ActionRecognitionSystem(num_classes=6, pretrained_backbone=False)
    # Load weights if available, else random (demo mode)
    if os.path.exists('checkpoints/best_model.pth'):
        action_model.load_state_dict(torch.load('checkpoints/best_model.pth', map_location=device))
        print("Loaded trained weights.")
    else:
        print("Warning: No weights found. Using random initialization.")
    
    action_model.to(device)
    action_model.eval()
    
    # Transforms
    transform = get_transforms('val')
    
    # 3. Load YOLOv8-Pose (Hand/Body)
    print("Loading YOLOv8-Pose Model...")
    # 'yolov8n-pose.pt' will download automatically
    pose_model = YOLO('yolov8n-pose.pt') 
    
    # 4. Emotion Setup
    # Try to load trained EmotionNet, else fallback to Haar
    print("Loading Emotion Model...")
    emotion_model = None
    emotion_transform = None
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    if os.path.exists('checkpoints/emotion_best.pth'):
        try:
            from models.emotion import EmotionNet
            from torchvision import transforms
            from PIL import Image
            
            emotion_model = EmotionNet(num_classes=7).to(device)
            emotion_model.load_state_dict(torch.load('checkpoints/emotion_best.pth', map_location=device))
            emotion_model.eval()
            print("Loaded EmotionNet weights.")
            
            emotion_transform = transforms.Compose([
                transforms.Resize((48, 48)),
                transforms.ToTensor(),
            ])
        except Exception as e:
            print(f"Failed to load EmotionNet: {e}")
            emotion_model = None
            
    # Fallback
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
    
    # 5. Webcam Loop
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Frame Buffer for R3D (16 frames)
    frame_buffer = deque(maxlen=16)
    
    # Prediction state
    current_action_label = "Buffering..."
    next_action_label = "..."
    emotion_label_text = "Neutral"
    
    print("Starting Loop. Press 'q' to quit.")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Resize for display/inference speed balance
        display_frame = cv2.resize(frame, (800, 600))
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        # --- A. Pose / Hand Detection (YOLO) ---
        # Run inference (suppress output)
        pose_results = pose_model(display_frame, verbose=False, conf=0.5)
        
        # Annotate Frame with Pose
        annotated_frame = pose_results[0].plot()
        
        # --- B. Emotion ---
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        emotion_label_text = "Neutral"
        
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # If we have the deep model
            if emotion_model:
                roi_gray = gray[y:y+h, x:x+w]
                roi_pil = Image.fromarray(roi_gray)
                roi_tensor = emotion_transform(roi_pil).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    emo_logits = emotion_model(roi_tensor)
                    emo_idx = torch.argmax(emo_logits, dim=1).item()
                    emotion_label_text = emotion_labels[emo_idx]
            else:
                # Fallback Heuristic
                roi_gray = gray[y:y+h, x:x+w]
                smiles = smile_cascade.detectMultiScale(roi_gray, 1.8, 20)
                if len(smiles) > 0:
                    emotion_label_text = "Happy"
                else:
                    emotion_label_text = "Neutral"
            
            cv2.putText(annotated_frame, emotion_label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            
        # --- C. Action Recognition ---
        # Preprocess frame for R3D (Resize to 224x224)
        r3d_frame = cv2.resize(rgb_frame, (224, 224))
        frame_buffer.append(r3d_frame)
        
        if len(frame_buffer) == 16 and frame_count % 4 == 0: # Predict every 4 frames
            # Stack
            frames_arr = np.stack(frame_buffer)
            # To Tensor
            if transform:
                # Manual prep for transform (T, H, W, C) -> (T, H, W, C) uint8
                tensor = torch.from_numpy(frames_arr) 
                tensor = transform(tensor) # returns (C, T, H, W)
            else:
                 tensor = torch.from_numpy(frames_arr).permute(3, 0, 1, 2).float() / 255.0
            
            input_tensor = tensor.unsqueeze(0).to(device)
            
            with torch.no_grad():
                curr_logits, next_logits = action_model(input_tensor)
                
            curr_pred = torch.argmax(curr_logits, dim=1).item()
            next_pred = torch.argmax(next_logits, dim=1).item()
            
            # Map random classes (since we have dummy model) to something generic
            current_action_label = f"Class {curr_pred}"
            next_action_label = f"Class {next_pred}"
            
        frame_count += 1
        
        # Overlay Info
        cv2.putText(annotated_frame, f"Action: {current_action_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Next: {next_action_label}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Emotion label is drawn on face box, but can add global if needed
        # cv2.putText(annotated_frame, f"Emotion: {emotion_label_text}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        cv2.imshow('Real-time Action System', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
