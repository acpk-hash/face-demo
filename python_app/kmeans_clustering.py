"""
K-Means Clustering for efficient 1-to-N face matching
"""

import numpy as np
from sklearn.cluster import KMeans
import pickle
import os
import time


class KMeansClustering:

    def __init__(self, n_clusters: int = 100, n_init: int = 10, max_iter: int = 300, random_state: int = 42):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.kmeans = None
        self.cluster_centers_ = None
        self.is_fitted = False

    def fit(self, features: np.ndarray):
        self.kmeans = KMeans(
            n_clusters=self.n_clusters, n_init=self.n_init,
            max_iter=self.max_iter, random_state=self.random_state, verbose=0
        )
        self.kmeans.fit(features)
        self.cluster_centers_ = self.kmeans.cluster_centers_
        self.is_fitted = True
        return self

    def predict(self, feature: np.ndarray) -> int:
        return self.kmeans.predict(feature.reshape(1, -1))[0]

    def predict_top_k(self, feature: np.ndarray, top_k: int = 3) -> np.ndarray:
        distances = np.linalg.norm(self.cluster_centers_ - feature, axis=1)
        return np.argsort(distances)[:top_k]

    def save(self, filepath: str):
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'kmeans': self.kmeans, 'cluster_centers': self.cluster_centers_,
                'n_clusters': self.n_clusters, 'is_fitted': self.is_fitted
            }, f)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        instance = cls(n_clusters=data['n_clusters'])
        instance.kmeans = data['kmeans']
        instance.cluster_centers_ = data['cluster_centers']
        instance.is_fitted = data['is_fitted']
        return instance
