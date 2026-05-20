import os
import torch
import torch.nn as nn

class SaveMixin:
    def save(self, file_path):
        directory = os.path.dirname(file_path) or "."
        os.makedirs(directory, exist_ok=True)
        torch.save(self.state_dict(), file_path)

class LinearQNet(SaveMixin, nn.Module):
    def __init__(self, input_size=11, hidden_size=128, output_size=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)

class DuelingQNet(SaveMixin, nn.Module):
    def __init__(self, input_size=11, hidden_size=128, output_size=3):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden_size, 1)
        self.advantage = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        features = self.feature(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))
    


class CNNDuelingQNet(SaveMixin, nn.Module):
    def __init__(self, input_channels=5, grid_h=11, grid_w=11, output_size=3):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.Mish(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.Mish(),

        )
        
    
        flatten_dim = 64 * grid_h * grid_w
        
        self.fc_shared = nn.Sequential(
            nn.Linear(flatten_dim, 512),
            nn.Mish(),
            nn.Linear(512, 256),
            nn.Mish()
        )
        
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, output_size)

    def forward(self, x):
        if x.dim() == 3: 
            x = x.unsqueeze(0)
            
        conv_out = self.conv(x)
        flat_out = torch.flatten(conv_out, 1)
        features = self.fc_shared(flat_out)
        
        value = self.value(features)
        advantage = self.advantage(features)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))

def build_model(model_name, input_size=11, hidden_size=128, output_size=3, input_channels=5, grid_h=11, grid_w=11):
    if model_name == "cnn_dueling_ddqn":
        return CNNDuelingQNet(input_channels, grid_h, grid_w, output_size)
    if "dueling" in model_name:
        return DuelingQNet(input_size, hidden_size, output_size)
    return LinearQNet(input_size, hidden_size, output_size)