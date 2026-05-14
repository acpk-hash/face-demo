"""
Image Masking Module - 4 masking strategies for privacy-preserving feature extraction
"""

import numpy as np
from PIL import Image
import cv2
import config


class ImageMasker:

    @staticmethod
    def add_gaussian_noise(image: np.ndarray, std: float = config.GAUSSIAN_NOISE_STD) -> np.ndarray:
        image_float = image.astype(np.float32) / 255.0
        noise = np.random.normal(0, std, image.shape)
        noisy_image = np.clip(image_float + noise, 0, 1)
        return (noisy_image * 255).astype(np.uint8)

    @staticmethod
    def random_block_occlusion(image: np.ndarray, block_size: int = config.BLOCK_MASK_SIZE) -> np.ndarray:
        h, w, _ = image.shape
        x = np.random.randint(0, max(w - block_size, 1))
        y = np.random.randint(0, max(h - block_size, 1))
        masked_image = image.copy()
        masked_image[y:y+block_size, x:x+block_size] = np.random.randint(
            0, 256, (block_size, block_size, 3), dtype=np.uint8)
        return masked_image

    @staticmethod
    def partial_occlusion(image: np.ndarray, occlusion_ratio: float = config.OCCLUSION_RATIO) -> np.ndarray:
        h, w, _ = image.shape
        mask = np.random.rand(h, w) < occlusion_ratio
        masked_image = image.copy()
        masked_image[mask] = np.random.randint(0, 256, mask.sum() * 3, dtype=np.uint8).reshape(-1, 3)
        return masked_image

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int = config.BLUR_KERNEL_SIZE) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def apply_mask(image: np.ndarray, mask_type: str = 'gaussian') -> np.ndarray:
        if mask_type == 'gaussian':
            return ImageMasker.add_gaussian_noise(image)
        elif mask_type == 'random_block':
            return ImageMasker.random_block_occlusion(image)
        elif mask_type == 'partial_occlusion':
            return ImageMasker.partial_occlusion(image)
        elif mask_type == 'blur':
            return ImageMasker.gaussian_blur(image)
        else:
            raise ValueError(f"Unsupported mask type: {mask_type}")
