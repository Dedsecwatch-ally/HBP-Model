
import torch
import argparse
import os
import sys
sys.path.append(os.getcwd())

from action_system.models.system import ActionRecognitionSystem

def export_onnx(checkpoint_path, output_path):
    device = torch.device('cpu')
    model = ActionRecognitionSystem(num_classes=101, pretrained_backbone=False) # False to avoid download if just checking graph
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print("Warning: No checkpoint found, exporting initialized model.")
        
    model.eval()
    
    # Dummy input: (B, C, T, H, W)
    # R3D_18 default: 16 frames, 112x112 or 224x224
    dummy_input = torch.randn(1, 3, 16, 224, 224)
    
    # Export
    torch.onnx.export(
        model, 
        dummy_input, 
        output_path,
        verbose=False,
        input_names=['video_input'],
        output_names=['current_action', 'next_action'],
        dynamic_axes={'video_input': {0: 'batch_size'}, 'current_action': {0: 'batch_size'}, 'next_action': {0: 'batch_size'}},
        opset_version=12
    )
    print(f"Model exported to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--output', type=str, default='action_model.onnx')
    args = parser.parse_args()
    
    export_onnx(args.checkpoint, args.output)
