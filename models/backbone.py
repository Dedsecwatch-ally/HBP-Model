
import torch
import torch.nn as nn
import torchvision.models.video as models

class ActionBackbone(nn.Module):
    def __init__(self, pretrained=True, freeze_params=False):
        super(ActionBackbone, self).__init__()
        # Load r3d_18
        if pretrained:
            weights = models.R3D_18_Weights.KINETICS400_V1
            self.model = models.r3d_18(weights=weights)
        else:
            self.model = models.r3d_18()

        if freeze_params:
            for param in self.model.parameters():
                param.requires_grad = False
                
        # Remove the original fc layer, we want features
        # R3D_18: layer4 output is (B, 512, T/8, H/16, W/16)
        # after avgpool: (B, 512, 1, 1, 1) -> flatten -> (B, 512)
        
        # We will keep the model up to avgpool, but we want to intercept before the FC
        # However, torchvision impl puts everything in sequences.
        # simpler way: replace fc with Identity, or just take everything before fc.
        
        # Let's inspect the structure roughly or just replace 'fc'.
        self.model.fc = nn.Identity()
        
    def forward(self, x):
        # x: (B, C, T, H, W)
        features = self.model(x)
        return features
