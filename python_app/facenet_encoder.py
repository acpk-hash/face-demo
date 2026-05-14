"""
FaceNet Feature Extraction with optional masking
"""

import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from typing import Optional
import config
from image_masker import ImageMasker


class FaceNetEncoder:

    def __init__(self, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        self.mtcnn = MTCNN(
            image_size=config.IMAGE_SIZE, margin=0, min_face_size=20,
            thresholds=[0.6, 0.7, 0.7], factor=0.709,
            post_process=True, device=self.device
        )

        self.encoder = InceptionResnetV1(
            pretrained=config.FACENET_MODEL, classify=False, device=self.device
        ).eval()

    def extract_feature(self, image: Image.Image, mask_type: Optional[str] = None) -> Optional[np.ndarray]:
        try:
            image_array = np.array(image)
            if mask_type:
                image_array = ImageMasker.apply_mask(image_array, mask_type)

            face_tensor = self.mtcnn(image_array)
            if face_tensor is None:
                return None

            with torch.no_grad():
                face_tensor = face_tensor.unsqueeze(0).to(self.device)
                feature = self.encoder(face_tensor)
                feature = feature.cpu().numpy().squeeze()

            feature = feature / np.linalg.norm(feature)
            return feature.astype(np.float32)
        except Exception:
            return None

    def get_aligned_face(self, image: Image.Image) -> Optional[np.ndarray]:
        """Return aligned face as uint8 numpy array, or None."""
        try:
            image_array = np.array(image)
            face_tensor = self.mtcnn(image_array)
            if face_tensor is None:
                return None
            face_np = ((face_tensor.permute(1, 2, 0).numpy() + 1.0) / 2.0 * 255).astype(np.uint8)
            return face_np
        except Exception:
            return None

    @staticmethod
    def normalize(feature: np.ndarray) -> list:
        feature = feature / np.linalg.norm(feature)
        return [round(v * 512) / 512 for v in feature]

    @staticmethod
    def twist_feature(feature: list) -> list:
        twisted = feature[:]
        for i in range(512):
            if i > 0:
                twisted[i] = -feature[512 - i]
        return twisted
