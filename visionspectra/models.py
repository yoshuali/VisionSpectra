import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectraNet(nn.Module):
    """Lightweight Spectral Reasoning Engine for Mobile/Edge Deployment."""
    def __init__(self, in_features: int = 128, num_classes: int = 10):
        super(SpectraNet, self).__init__()
        
        # Encoder: 1D convolutions for spectral pattern extraction
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x shape: (batch_size, 1, in_features)
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)
