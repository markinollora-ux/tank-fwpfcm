# -*- coding: utf-8 -*-
"""
DBSCAN + TANK 预处理模块

TANK: Topology Adaptive Neighborhood Kernel
- 使用邻域核加权进行局部平滑，提升噪声鲁棒性
- 结合 DBSCAN 噪声标记，对疑似离群样本使用更强平滑
"""

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


class DBSCANTANK:
    """
    DBSCAN + TANK 预处理器。
    """

    def __init__(
        self,
        eps=None,
        min_samples=5,
        k_neighbors=10,
        kernel_gamma=None,
        blend=0.35,
        noise_blend=0.70,
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.k_neighbors = k_neighbors
        self.kernel_gamma = kernel_gamma
        self.blend = blend
        self.noise_blend = noise_blend

        self.dbscan_ = None
        self.nn_ = None
        self.X_train_ = None
        self.dbscan_labels_ = None
        self.core_mask_ = None
        self.kdist_ref_ = None
        self.gamma_ = None

    def _estimate_eps(self, X):
        n = X.shape[0]
        k = max(2, min(self.min_samples, n - 1))
        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(X)
        dists, _ = nn.kneighbors(X)
        k_dists = dists[:, -1]
        eps = np.median(k_dists) * 1.5
        return float(max(eps, 1e-6))

    def _kernel_smooth(self, X_query, neighbor_dist, neighbor_idx, blend_arr):
        # RBF 核权重
        w = np.exp(-self.gamma_ * (neighbor_dist ** 2))
        w_sum = np.sum(w, axis=1, keepdims=True) + 1e-10
        w = w / w_sum

        # 邻域核均值
        nbr_vals = self.X_train_[neighbor_idx]  # [Nq, K, D]
        neigh_mean = np.sum(w[:, :, None] * nbr_vals, axis=1)

        # 自适应融合
        return (1.0 - blend_arr[:, None]) * X_query + blend_arr[:, None] * neigh_mean

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        if n < 3:
            raise ValueError("样本数过少，无法执行 DBSCAN+TANK")

        eps = self.eps if self.eps is not None else self._estimate_eps(X)
        self.dbscan_ = DBSCAN(eps=eps, min_samples=self.min_samples)
        self.dbscan_labels_ = self.dbscan_.fit_predict(X)
        self.core_mask_ = self.dbscan_labels_ >= 0

        k = max(2, min(self.k_neighbors, n))
        self.nn_ = NearestNeighbors(n_neighbors=k)
        self.nn_.fit(X)
        dists, idx = self.nn_.kneighbors(X)

        self.kdist_ref_ = dists[:, -1]
        sigma = np.median(self.kdist_ref_) + 1e-10
        self.gamma_ = self.kernel_gamma if self.kernel_gamma is not None else 1.0 / (2.0 * sigma * sigma)
        self.X_train_ = X

        # 根据 DBSCAN 标签给不同融合强度
        blend_arr = np.where(self.core_mask_, self.blend, self.noise_blend)
        self.X_train_smooth_ = self._kernel_smooth(X, dists, idx, blend_arr)
        return self

    def transform(self, X):
        if self.nn_ is None:
            raise ValueError("请先调用 fit()")

        X = np.asarray(X, dtype=float)
        dists, idx = self.nn_.kneighbors(X)

        # 测试样本的“疑似噪声”判定：k距离大于训练分位阈值
        thr = np.percentile(self.kdist_ref_, 90)
        is_noise_like = dists[:, -1] > thr
        blend_arr = np.where(is_noise_like, self.noise_blend, self.blend)

        return self._kernel_smooth(X, dists, idx, blend_arr)

    def fit_transform(self, X):
        self.fit(X)
        return self.X_train_smooth_

