# -*- coding: utf-8 -*-
"""
统一端到端接口：
GBPA -> m_empty -> FWPFCM
"""

import numpy as np

try:
    from .enhanced_gbpa import EnhancedGBPA
    from .fwpfcm import FWPFCM
except ImportError:
    from enhanced_gbpa import EnhancedGBPA
    from fwpfcm import FWPFCM


class GETPipeline:
    """
    GET-FWPFCM-FGS 的核心契约流水线（不含FGS与可视化）。
    """

    def __init__(self, gbpa_config=None, fwpfcm_config=None):
        self.gbpa_config = gbpa_config or {}
        self.fwpfcm_config = fwpfcm_config or {}

    def run(self, X_train, y_train, X_test):
        """
        执行统一契约流程：
        1) 训练 GBPA
        2) 计算训练/测试 m(∅)
        3) 用训练 m(∅) 初始化并训练 FWPFCM
        4) 预测测试集
        """
        gbpa = EnhancedGBPA(**self.gbpa_config)
        gbpa.train_models(X_train, y_train)

        gbpa_matrix_train, m_empty_train = gbpa.calculate_gbpa(X_train)
        gbpa_matrix_test, m_empty_test = gbpa.calculate_gbpa(X_test)
        unknown_labels, unknown_info = gbpa.detect_unknown_classes(X_test, m_empty_test)

        # -------- GBPA 引导初始化：V(0), U(0), T(0), w_i --------
        n_clusters = int(self.fwpfcm_config.get('n_clusters', len(gbpa.models)))
        masses = gbpa_matrix_train[:, :n_clusters]

        # V(0)：按 m_i(Cj) 加权的代表性中心
        denom = masses.sum(axis=0) + 1e-10
        init_centers = (masses.T @ X_train) / denom[:, None]

        # U(0)：按距离公式初始化（与 FCM 一致，避免 0/0）
        diff = X_train[None, :, :] - init_centers[:, None, :]
        dist_sq = (diff ** 2).sum(axis=2)
        dist_sq = dist_sq.clip(1e-20, None)
        m_val = float(self.fwpfcm_config.get('m', 2.0))
        exponent = 1.0 / (m_val - 1.0)
        inv_dist_pow = dist_sq ** (-exponent)
        sum_inv = inv_dist_pow.sum(axis=0, keepdims=True)
        init_U = inv_dist_pow / (sum_inv + 1e-20)

        # T(0)：基于距离的典型性初始化（与 FWPFCM 内部一致的形式）
        eta_val = float(self.fwpfcm_config.get('eta', 2.0))
        b_val = float(self.fwpfcm_config.get('b', 0.01))
        init_T = np.zeros_like(init_U)
        for k in range(n_clusters):
            gamma_k = np.sum((init_U[k, :] ** m_val) * dist_sq[k, :]) / (np.sum(init_U[k, :] ** m_val) + 1e-10) + 1e-10
            init_T[k, :] = 1.0 / (1.0 + (b_val * dist_sq[k, :] / gamma_k) ** (1.0 / (eta_val - 1.0 + 1e-10)))
        init_T = init_T.clip(1e-10, 1.0 - 1e-10)

        # w_i：样本可靠性权重（默认用 1-m(∅)）
        sample_weights = (1.0 - m_empty_train).clip(0.05, 1.0)

        fwpfcm = FWPFCM(**self.fwpfcm_config)
        fwpfcm.fit(
            X_train,
            y_train=y_train,
            gbpa_empty_mass=m_empty_train,
            init_centers=init_centers,
            init_U=init_U,
            init_T=init_T,
            sample_weights=sample_weights
        )
        test_predictions = fwpfcm.predict(X_test)

        return {
            'gbpa': gbpa,
            'fwpfcm': fwpfcm,
            'gbpa_matrix_train': gbpa_matrix_train,
            'gbpa_matrix_test': gbpa_matrix_test,
            'm_empty_train': m_empty_train,
            'm_empty_test': m_empty_test,
            'unknown_labels': unknown_labels,
            'unknown_info': unknown_info,
            'test_predictions': test_predictions,
        }

