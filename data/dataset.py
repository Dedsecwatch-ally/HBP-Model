
import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
import numpy as np

class ActionDataset(Dataset):
    def __init__(self, metadata_file, root_dir, num_frames=16, transform=None, sample_fps=8):
        """
        Args:
            metadata_file (str): Path to CSV with columns [path, label, next_label]
            root_dir (str): Root directory for video files
            num_frames (int): Number of frames to sample
            transform (callable): Transform to apply to the video tensor
            sample_fps (int): FPS to sample at (approximate)
        """
        try:
            self.metadata = pd.read_csv(metadata_file)
        except Exception as e:
            # Fallback for testing/dummy usage if file doesn't exist
            print(f"Warning: Could not read metadata file {metadata_file}. Creating empty dataframe.")
            self.metadata = pd.DataFrame(columns=['path', 'label', 'next_label'])

        self.root_dir = root_dir
        self.num_frames = num_frames
        self.transform = transform
        self.sample_fps = sample_fps

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        video_path = os.path.join(self.root_dir, row['path'])
        label = row['label']
        # Handle next_label, defaulting to -1 or similar if not present
        next_label = row['next_label'] if 'next_label' in row else -1
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise IOError(f"Cannot open video {video_path}")
                
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if native_fps <= 0: native_fps = 25 # fallback
            
            # Simple uniform sampling strategy
            interval = max(1, int(native_fps / self.sample_fps))
            
            # If video is too short for required frames at this interval, reduce interval
            if total_frames < self.num_frames * interval:
                interval = max(1, total_frames // self.num_frames)

            # Select frame indices
            # Center the clip
            clip_len = self.num_frames * interval
            if total_frames > clip_len:
                start = (total_frames - clip_len) // 2
            else:
                start = 0
            
            indices = np.arange(start, start + clip_len, interval)[:self.num_frames]
            
            # Ensure we have exactly num_frames
            if len(indices) < self.num_frames:
                 indices = np.pad(indices, (0, self.num_frames - len(indices)), mode='edge')
            
            frames_list = []
            for frame_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames_list.append(frame)
                else:
                    # Fallback if read fails
                    frames_list.append(np.zeros((224, 224, 3), dtype=np.uint8))
            cap.release()
            
            frames = np.stack(frames_list) # (T, H, W, C)
            frames = torch.from_numpy(frames) # (T, H, W, C)
            
            if self.transform:
                frames = self.transform(frames)
            else:
                # Manual conversion: (T, H, W, C) -> (C, T, H, W)
                frames = frames.permute(3, 0, 1, 2).float() / 255.0
                
            return frames, label, next_label

        except Exception as e:
            print(f"Error loading {video_path}: {e}")
            # Return dummy tensor in case of corruption, to avoid crashing training
            # (C, T, H, W)
            return torch.zeros((3, self.num_frames, 224, 224)), -1, -1
