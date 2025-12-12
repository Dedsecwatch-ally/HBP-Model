
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms._transforms_video as VT

def get_transforms(mode='train', crop_size=224):
    if mode == 'train':
        return T.Compose([
            VT.ToTensorVideo(),
            VT.RandomHorizontalFlipVideo(),
            VT.RandomResizedCropVideo(crop_size),
            VT.NormalizeVideo(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
        ])
    else:
        return T.Compose([
            VT.ToTensorVideo(),
            VT.CenterCropVideo(crop_size),
            VT.NormalizeVideo(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
        ])
