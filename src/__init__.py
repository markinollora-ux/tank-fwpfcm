# -*- coding: utf-8 -*-
"""
GET-FWPFCM-FGS: 开放世界未知目标发现方法

基于广义证据理论（GET）与特征加权可能性模糊C均值（FWPFCM）
结合模糊间隙统计（FGS）的开放世界未知目标发现方法。

核心模块:
    - enhanced_gbpa: 增强的GBPA计算与未知类别检测
    - fwpfcm: 特征加权可能性模糊C均值聚类
    - fgs: 模糊间隙统计确定最优聚类数
    - evidence_silhouette: 证据轮廓系数评估
    - visualization: 可视化模块
    - data_loader: 数据集加载器
    - experiment_runner: 实验运行器

作者: Lingma
版本: 1.0
日期: 2026-03
"""

__version__ = '1.0.0'
__author__ = 'Lingma'

from .enhanced_gbpa import EnhancedGBPA
from .fwpfcm import FWPFCM
from .evidence_silhouette import EvidenceSilhouetteCoefficient
from .data_loader import DataLoader
from .visualization import Visualizer
from .experiment_runner import ExperimentRunner
from .pipeline import GETPipeline
from .dbscan_tank import DBSCANTANK
from .german_tank import RLTANK

__all__ = [
    'EnhancedGBPA',
    'FWPFCM',
    'EvidenceSilhouetteCoefficient',
    'DataLoader',
    'Visualizer',
    'ExperimentRunner',
    'GETPipeline',
    'DBSCANTANK',
    'RLTANK'
]
