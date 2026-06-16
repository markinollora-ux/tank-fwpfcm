# -*- coding: utf-8 -*-
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class RLTANK:
    """German Tank Problem based TANK (non-RL)."""

    def __init__(self, min_samples=5, k_neighbors=12, random_state=42, **kwargs):
        self.min_samples = min_samples
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.denoise_strength = float(kwargs.get("denoise_strength", 0.50))
        self.unknown_strength = float(kwargs.get("unknown_strength", 0.28))
        self.uncertainty_threshold = float(kwargs.get("uncertainty_threshold", 0.55))
        self.open_ratio_threshold = float(kwargs.get("open_ratio_threshold", 0.45))
        # 使用训练集分位数作为阈值，使各数据集上「被改写」比例更稳定（相对固定 0.xx 阈值）
        self.use_percentile_thresholds = bool(kwargs.get("use_percentile_thresholds", True))
        self.denoise_unc_quantile = float(kwargs.get("denoise_unc_quantile", 0.70))
        self.unknown_unc_quantile = float(kwargs.get("unknown_unc_quantile", 0.86))
        self.unknown_open_quantile = float(kwargs.get("unknown_open_quantile", 0.78))
        # 与分位阈值取 max，避免在 unc 整体偏低时仍对大量「不够不确定」的点做平滑
        self.denoise_unc_min_abs = kwargs.get("denoise_unc_min_abs")
        self.unknown_unc_min_abs = kwargs.get("unknown_unc_min_abs")
        self.unknown_opn_min_abs = kwargs.get("unknown_opn_min_abs")
        self.adaptive_enable = bool(kwargs.get("adaptive_enable", True))
        self.gate_noise_max = float(kwargs.get("gate_noise_max", 0.12))
        self.gate_uncertainty_min = float(kwargs.get("gate_uncertainty_min", 0.085))
        self.gate_uncertainty_max = float(kwargs.get("gate_uncertainty_max", 0.11))
        # 为 True 时用训练集 unc 的全局均值落在 [min,max] 才启用（易把多数集挡在门外）
        self.gate_use_mean_uncertainty_band = bool(kwargs.get("gate_use_mean_uncertainty_band", False))
        self.gate_min_features = int(kwargs.get("gate_min_features", 5))
        self.gate_max_features = int(kwargs.get("gate_max_features", 8))
        self.gate_max_samples = int(kwargs.get("gate_max_samples", 1000))
        self.pca_ = None
        self.nn_ = None
        self.dbscan_ = None
        self.dbscan_labels_ = None
        self.X_train_ = None
        self.serial_ids_ = None
        self.enable_transform_ = True
        self.training_stats_ = {}
        self._thr_unc_denoise = None
        self._thr_unc_unknown = None
        self._thr_opn_unknown = None

    @staticmethod
    def _german_estimate(max_id, k):
        m = float(max(max_id, 1))
        k = float(max(k, 1))
        return m + (m / k) - 1.0

    def _estimate_eps(self, Z):
        n = Z.shape[0]
        k = max(2, min(self.min_samples, n - 1))
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
        dists, _ = nn.kneighbors(Z)
        return float(max(np.median(dists[:, -1]) * 1.5, 1e-6))

    def _uncertainty(self, Z):
        dists, idx = self.nn_.kneighbors(Z)
        d_nei = dists[:, 1:]
        i_nei = idx[:, 1:]
        mean_knn = np.mean(d_nei, axis=1)
        nei_labels = self.dbscan_labels_[i_nei]
        ref_labels = self.dbscan_labels_[np.clip(idx[:, 0], 0, len(self.dbscan_labels_) - 1)]
        cons = np.mean(nei_labels == ref_labels[:, None], axis=1)
        dist_comp = (mean_knn - np.min(mean_knn)) / (np.ptp(mean_knn) + 1e-10)
        unc = 0.7 * (1.0 - np.clip(cons, 0.0, 1.0)) + 0.3 * dist_comp
        return np.clip(unc, 0.0, 1.0), idx

    def _open_ratio(self, idx):
        n = len(self.serial_ids_)
        nei_ids = self.serial_ids_[idx[:, 1:]]
        max_ids = np.max(nei_ids, axis=1)
        k = nei_ids.shape[1]
        n_hat = np.array([self._german_estimate(m, k) for m in max_ids], dtype=float)
        return np.clip((n_hat - k) / max(n - k, 1), 0.0, 1.0)

    @staticmethod
    def _pct(a, q):
        a = np.asarray(a, dtype=float)
        if a.size == 0:
            return 0.0
        q = float(q)
        # 支持 (0,1] 分位或 [0,100] 百分位
        if q <= 1.0 + 1e-12:
            q = q * 100.0
        q = float(np.clip(q, 0.0, 100.0))
        return float(np.percentile(a, q))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.X_train_ = X
        n, d = X.shape
        n_comp = min(max(2, d // 2), d, 10)
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        Z = self.pca_.fit_transform(X)
        k = max(3, min(self.k_neighbors, n))
        self.nn_ = NearestNeighbors(n_neighbors=k).fit(Z)
        eps = self._estimate_eps(Z)
        self.dbscan_ = DBSCAN(eps=eps, min_samples=self.min_samples)
        self.dbscan_labels_ = self.dbscan_.fit_predict(Z)
        order = np.argsort(Z[:, 0])
        serial = np.zeros(n, dtype=int)
        serial[order] = np.arange(1, n + 1)
        self.serial_ids_ = serial
        unc, idx = self._uncertainty(Z)
        opn = self._open_ratio(idx)
        noise_ratio = float(np.mean(self.dbscan_labels_ == -1))
        unc_mean = float(np.mean(unc))
        opn_mean = float(np.mean(opn))

        if self.adaptive_enable:
            cond = (
                (n <= self.gate_max_samples)
                and (d >= self.gate_min_features)
                and (d <= self.gate_max_features)
                and (noise_ratio <= self.gate_noise_max)
            )
            if self.gate_use_mean_uncertainty_band:
                cond = cond and (self.gate_uncertainty_min <= unc_mean <= self.gate_uncertainty_max)
            self.enable_transform_ = bool(cond)
        else:
            self.enable_transform_ = True

        if self.use_percentile_thresholds:
            qu_d = float(self.denoise_unc_quantile)
            qu_u = float(self.unknown_unc_quantile)
            qo_u = float(self.unknown_open_quantile)
            if qu_u < qu_d:
                qu_u = qu_d
            self._thr_unc_denoise = self._pct(unc, qu_d)
            self._thr_unc_unknown = self._pct(unc, qu_u)
            self._thr_opn_unknown = self._pct(opn, qo_u)
            if self.denoise_unc_min_abs is not None:
                self._thr_unc_denoise = max(self._thr_unc_denoise, float(self.denoise_unc_min_abs))
            if self.unknown_unc_min_abs is not None:
                self._thr_unc_unknown = max(self._thr_unc_unknown, float(self.unknown_unc_min_abs))
            if self.unknown_opn_min_abs is not None:
                self._thr_opn_unknown = max(self._thr_opn_unknown, float(self.unknown_opn_min_abs))
            if self._thr_unc_unknown < self._thr_unc_denoise:
                self._thr_unc_unknown = self._thr_unc_denoise
        else:
            self._thr_unc_denoise = float(self.uncertainty_threshold)
            self._thr_unc_unknown = float(self.uncertainty_threshold)
            self._thr_opn_unknown = float(self.open_ratio_threshold)

        self.training_stats_ = {
            "noise_ratio": noise_ratio,
            "unc_mean": unc_mean,
            "open_mean": opn_mean,
            "adaptive_enabled": bool(self.enable_transform_),
            "use_percentile_thresholds": bool(self.use_percentile_thresholds),
            "thr_unc_denoise": self._thr_unc_denoise,
            "thr_unc_unknown": self._thr_unc_unknown,
            "thr_opn_unknown": self._thr_opn_unknown,
        }
        return self

    def transform(self, X):
        if self.pca_ is None:
            raise ValueError("请先调用 fit()")
        X = np.asarray(X, dtype=float)
        if not self.enable_transform_:
            return X.copy(), np.zeros(X.shape[0], dtype=int)
        Z = self.pca_.transform(X)
        unc, idx = self._uncertainty(Z)
        opn = self._open_ratio(idx)
        neigh_mean = np.mean(self.X_train_[idx[:, 1:]], axis=1)
        X_out = X.copy()
        actions = np.zeros(X.shape[0], dtype=int)
        t_d = self._thr_unc_denoise
        t_u = self._thr_unc_unknown
        t_o = self._thr_opn_unknown
        for i in range(X.shape[0]):
            if unc[i] >= t_u and opn[i] >= t_o:
                actions[i] = 2
                X_out[i] = X_out[i] + self.unknown_strength * (X_out[i] - neigh_mean[i])
            elif unc[i] >= t_d:
                actions[i] = 1
                w = self.denoise_strength
                X_out[i] = (1.0 - w) * X_out[i] + w * neigh_mean[i]
        return X_out, actions

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
