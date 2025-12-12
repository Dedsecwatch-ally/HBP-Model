
import torch
import torch.nn as nn

class TemporalPredictor(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_layers=1, num_classes=101):
        super(TemporalPredictor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x: (B, input_dim) - this is single step prediction from clip embedding
        # If we want true temporal prediction from sequential clips, input should be (B, Seq, input_dim)
        
        # For this system's "Next Action" based on a single clip, we might just map 
        # clip embedding -> next action.
        # But if we want to model history, we need a hidden state.
        
        # Scenario A: Simple mapping (MLP)
        # Scenario B: RNN updating state.
        
        # Let's do a simple MLP for "single clip lookahead" first as per plan, 
        # but using LSTM modules implies we might process a sequence of clips.
        
        # Let's assume input is a sequence of embeddings (1 for now if single clip)
        if x.dim() == 2:
            x = x.unsqueeze(1) # (B, 1, input_dim)
            
        out, (hn, cn) = self.lstm(x)
        # out: (B, Seq, hidden)
        
        # Predict based on last step
        logits = self.fc(out[:, -1, :])
        return logits
