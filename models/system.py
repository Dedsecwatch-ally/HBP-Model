
import torch
import torch.nn as nn
from .backbone import ActionBackbone
from .predictor import TemporalPredictor

class ActionRecognitionSystem(nn.Module):
    def __init__(self, num_classes, pretrained_backbone=True):
        super(ActionRecognitionSystem, self).__init__()
        self.backbone = ActionBackbone(pretrained=pretrained_backbone)
        
        # Classifier for current action
        # Backbone output is 512
        self.classifier = nn.Linear(512, num_classes)
        
        # Predictor for next action
        self.predictor = TemporalPredictor(input_dim=512, num_classes=num_classes)
        
    def forward(self, x):
        # x: (B, C, T, H, W)
        features = self.backbone(x) # (B, 512)
        
        current_logits = self.classifier(features)
        next_logits = self.predictor(features)
        
        return current_logits, next_logits
