"""
Pre-compute FaceNet features for all LFW images and train K-Means on real features.
Outputs:
  - lfw_all_features.npz  (features, persons, filenames)
  - lfw_kmeans.pkl         (K-Means model trained on real features)
"""

import os
import sys
import glob
import time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facenet_encoder import FaceNetEncoder
from kmeans_clustering import KMeansClustering
import config

LFW_DIR = "/home/luck/xzy/BioVite_sim/lfw_dataset/lfw"
OUTPUT_FEATURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lfw_all_features.npz")
OUTPUT_KMEANS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lfw_kmeans.pkl")


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading FaceNet encoder...")
    encoder = FaceNetEncoder(device=device)

    # Collect all image paths
    all_images = sorted(glob.glob(os.path.join(LFW_DIR, "*", "*.jpg")))
    total = len(all_images)
    print(f"Found {total} images in {LFW_DIR}")

    features_list = []
    persons_list = []
    filenames_list = []
    failed = 0

    t0 = time.time()
    for i, img_path in enumerate(all_images):
        person_name = os.path.basename(os.path.dirname(img_path))
        filename = os.path.basename(img_path)

        try:
            img_pil = Image.open(img_path).convert('RGB')
            feat = encoder.extract_feature(img_pil, mask_type=None)
            if feat is None:
                failed += 1
                continue
            features_list.append(feat)
            persons_list.append(person_name)
            filenames_list.append(filename)
        except Exception as e:
            failed += 1
            continue

        if (i + 1) % 500 == 0 or (i + 1) == total:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (total - i - 1) / rate
            print(f"  [{i+1}/{total}] extracted: {len(features_list)}, failed: {failed}, "
                  f"rate: {rate:.1f} img/s, ETA: {eta:.0f}s")

    elapsed_total = time.time() - t0
    print(f"\nDone. {len(features_list)} features extracted, {failed} failed, {elapsed_total:.1f}s total")

    # Save features
    features = np.array(features_list, dtype=np.float32)
    persons = np.array(persons_list)
    filenames = np.array(filenames_list)
    print(f"Features shape: {features.shape}")

    np.savez_compressed(OUTPUT_FEATURES, features=features, persons=persons, filenames=filenames)
    print(f"Saved {OUTPUT_FEATURES} ({os.path.getsize(OUTPUT_FEATURES) / 1024 / 1024:.1f} MB)")

    # Train K-Means on real features
    print(f"\nTraining K-Means (K={config.N_CLUSTERS}) on {len(features)} real features...")
    t1 = time.time()
    kmeans = KMeansClustering(n_clusters=config.N_CLUSTERS)
    kmeans.fit(features)
    kmeans.save(OUTPUT_KMEANS)
    print(f"K-Means trained in {time.time() - t1:.1f}s")
    print(f"Saved {OUTPUT_KMEANS} ({os.path.getsize(OUTPUT_KMEANS) / 1024:.1f} KB)")

    # Print cluster distribution
    labels = kmeans.kmeans.labels_
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\nCluster distribution: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}, median={np.median(counts):.1f}")

    # Count unique persons
    unique_persons = len(set(persons_list))
    print(f"\nSummary: {len(features_list)} images, {unique_persons} unique persons, "
          f"{config.N_CLUSTERS} clusters")


if __name__ == "__main__":
    main()
