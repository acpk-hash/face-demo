"""
Learned Face Decoder - reconstructs faces from 512-d feature vectors.
Used to demonstrate the reconstruction attack.
"""

import torch
import torch.nn as nn
import numpy as np
import os


class FaceDecoder(nn.Module):
    """Convolutional decoder: 512-d -> 3x160x160 face image."""

    def __init__(self, latent_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512 * 5 * 5),
            nn.BatchNorm1d(512 * 5 * 5),
            nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 512, 5, 5)
        return self.decoder(x)


def load_decoder(model_path="face_decoder.pth", device="cpu"):
    """Load pre-trained face decoder."""
    decoder = FaceDecoder(latent_dim=512).to(device)
    if os.path.exists(model_path):
        decoder.load_state_dict(torch.load(model_path, map_location=device))
    decoder.eval()
    return decoder


def decode_feature(decoder, feature_np, device="cpu"):
    """Decode a 512-d feature into a 160x160x3 uint8 image."""
    with torch.no_grad():
        feat_tensor = torch.tensor(feature_np, dtype=torch.float32).unsqueeze(0).to(device)
        recon = decoder(feat_tensor).cpu().squeeze(0)
        img = ((recon.permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).clip(0, 255).astype(np.uint8)
    return img
