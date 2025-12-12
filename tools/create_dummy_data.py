import os
import cv2
import numpy as np
import pandas as pd
import random

def create_dummy_video(path, num_frames=30, width=224, height=224):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, 10.0, (width, height))
    
    color = np.random.randint(0, 255, 3, dtype=np.uint8)
    
    for _ in range(num_frames):
        frame = np.full((height, width, 3), color, dtype=np.uint8)
        # Add some noise
        noise = np.random.randint(0, 50, (height, width, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        out.write(frame)
        
    out.release()

def main():
    root = "data_dummy"
    video_dir = os.path.join(root, "videos")
    os.makedirs(video_dir, exist_ok=True)
    
    data = []
    num_samples = 20
    
    print(f"Generating {num_samples} dummy videos in {video_dir}...")
    
    for i in range(num_samples):
        filename = f"video_{i:03d}.mp4"
        path = os.path.join(video_dir, filename)
        create_dummy_video(path)
        
        label = random.randint(0, 5) # 6 classes
        next_label = random.randint(0, 5)
        
        data.append({
            "path": os.path.join("videos", filename),
            "label": label,
            "next_label": next_label
        })
        
    df = pd.DataFrame(data)
    
    # Split
    train_df = df.iloc[:16]
    val_df = df.iloc[16:]
    
    train_df.to_csv(os.path.join(root, "train.csv"), index=False)
    val_df.to_csv(os.path.join(root, "val.csv"), index=False)
    
    print("Dummy data created.")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

if __name__ == "__main__":
    main()
