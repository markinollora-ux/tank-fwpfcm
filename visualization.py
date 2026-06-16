# -*- coding: utf-8 -*-
"""
可视化模块

本模块实现了5种可视化功能：
1. 聚类结果散点图（2D PCA降维）
2. m(∅)分布直方图
3. 特征权重柱状图
4. FGS曲线图
5. 收敛曲线图

作者: Lingma
日期: 2026-03-13
版本: 1.0
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns


class Visualizer:
    """
    可视化类
    
    提供5种常用的可视化功能：
    - 聚类结果散点图
    - m(∅)分布直方图
    - 特征权重柱状图
    - FGS曲线图
    - 收敛曲线图
    
    示例:
        >>> from visualization import Visualizer
        >>> viz = Visualizer()
        >>> viz.plot_clustering_scatter(X, labels, "聚类结果", "result.png")
        >>> viz.show()  # 显示所有图表
    """
    
    def __init__(self, figsize=(10, 6), style='seaborn-v0_8-whitegrid'):
        """
        初始化可视化器
        
        参数:
            figsize (tuple): 默认图形大小
            style (str): matplotlib 样式
        """
        self.figsize = figsize
        self.style = style
        
        # 设置样式
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        # 配置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        self.figures = []
    
    def plot_clustering_scatter(self, X, labels, title="聚类结果", save_path=None, 
                              use_pca=True, alpha=0.6):
        """
        绘制聚类结果散点图
        
        如果数据维度大于2，使用PCA降维到2维。
        
        参数:
            X (ndarray): 数据矩阵，形状 (n_samples, n_features)
            labels (ndarray): 聚类标签，形状 (n_samples,)
            title (str): 图表标题
            save_path (str, optional): 保存路径
            use_pca (bool): 是否使用PCA降维（当维度>2时）
            alpha (float): 透明度
        
        返回:
            fig: matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 处理高维数据
        if X.shape[1] > 2:
            if use_pca:
                pca = PCA(n_components=2)
                X_plot = pca.fit_transform(X)
                print(f"   PCA降维: {X.shape[1]} -> 2 (解释方差: {np.sum(pca.explained_variance_ratio_):.2%})")
                xlabel = f"PC1 ({pca.explained_variance_ratio_[0]:.2%})"
                ylabel = f"PC2 ({pca.explained_variance_ratio_[1]:.2%})"
            else:
                X_plot = X[:, :2]
                xlabel = "Feature 1"
                ylabel = "Feature 2"
        else:
            X_plot = X
            xlabel = "Feature 1"
            ylabel = "Feature 2"
        
        # 绘制散点图
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = (labels == label)
            label_name = f"Cluster {int(label)}" if label >= 0 else "Unknown"
            ax.scatter(X_plot[mask, 0], X_plot[mask, 1], 
                      c=[colors[i]], label=label_name, 
                      alpha=alpha, s=50, edgecolors='k', linewidth=0.5)
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   保存散点图: {save_path}")
        
        self.figures.append(fig)
        return fig
    
    def plot_m_empty_histogram(self, m_empty, threshold=None, title="m(∅)分布", 
                            save_path=None, bins=30, kde=True):
        """
        绘制 m(∅) 分布直方图
        
        参数:
            m_empty (ndarray): m(∅) 值数组，形状 (n_samples,)
            threshold (float, optional): 动态阈值，会绘制一条竖线
            title (str): 图表标题
            save_path (str, optional): 保存路径
            bins (int): 直方图的柱子数量
            kde (bool): 是否绘制核密度估计曲线
        
        返回:
            fig: matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制直方图
        n, bins_edge, patches = ax.hist(m_empty, bins=bins, alpha=0.7, 
                                       color='steelblue', edgecolor='black', linewidth=1)
        
        # 核密度估计
        if kde:
            from scipy.stats import gaussian_kde
            kde_func = gaussian_kde(m_empty)
            x_range = np.linspace(m_empty.min(), m_empty.max(), 200)
            kde_curve = kde_func(x_range)
            ax.plot(x_range, kde_curve, 'r-', linewidth=2, label='KDE')
        
        # 绘制阈值线
        if threshold is not None:
            ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, 
                      label=f'Threshold = {threshold:.4f}')
            ax.text(threshold, ax.get_ylim()[1] * 0.9, f'τ={threshold:.3f}', 
                   color='red', fontsize=12, ha='left', va='top', 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 绘制统计信息
        mean_val = np.mean(m_empty)
        std_val = np.std(m_empty)
        median_val = np.median(m_empty)
        
        stats_text = f'Mean: {mean_val:.4f}\nStd: {std_val:.4f}\nMedian: {median_val:.4f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('m(∅)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   保存m(∅)分布图: {save_path}")
        
        self.figures.append(fig)
        return fig
    
    def plot_feature_weights(self, weights, feature_names=None, title="特征权重", 
                           save_path=None, horizontal=False):
        """
        绘制特征权重柱状图
        
        参数:
            weights (ndarray): 特征权重数组，形状 (n_features,)
            feature_names (list, optional): 特征名称列表
            title (str): 图表标题
            save_path (str, optional): 保存路径
            horizontal (bool): 是否水平绘制
        
        返回:
            fig: matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        n_features = len(weights)
        
        # 默认特征名称
        if feature_names is None:
            feature_names = [f'F{i+1}' for i in range(n_features)]
        
        # 颜色映射
        colors = plt.cm.viridis(np.linspace(0, 1, n_features))
        
        if horizontal:
            # 水平柱状图
            y_pos = np.arange(n_features)
            bars = ax.barh(y_pos, weights, align='center', color=colors, edgecolor='black')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_names)
            ax.set_xlabel('Weight', fontsize=12)
            ax.set_ylabel('Feature', fontsize=12)
        else:
            # 垂直柱状图
            x_pos = np.arange(n_features)
            bars = ax.bar(x_pos, weights, align='center', color=colors, edgecolor='black')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(feature_names, rotation=45, ha='right')
            ax.set_ylabel('Weight', fontsize=12)
            ax.set_xlabel('Feature', fontsize=12)
        
        # 在柱子上显示数值
        for bar in bars:
            width = bar.get_width()
            if horizontal:
                ax.text(width, bar.get_y() + bar.get_height()/2, 
                       f'{width:.3f}', ha='left', va='center', fontsize=9)
            else:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height, 
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y' if horizontal else 'x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   保存特征权重图: {save_path}")
        
        self.figures.append(fig)
        return fig
    
    def plot_fgs_curve(self, K_range, gap_values, sk_values=None, optimal_k=None, 
                     title="FGS Gap曲线", save_path=None):
        """
        绘制 FGS Gap 曲线图
        
        参数:
            K_range (ndarray): K 值范围
            gap_values (ndarray): Gap 值数组
            sk_values (ndarray, optional): 标准误数组
            optimal_k (int, optional): 最优 K 值（会高亮显示）
            title (str): 图表标题
            save_path (str, optional): 保存路径
        
        返回:
            fig: matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制 Gap 曲线
        ax.plot(K_range, gap_values, 'b-o', linewidth=2, markersize=8, 
               label='Gap(K)')
        
        # 绘制标准误区域
        if sk_values is not None:
            ax.fill_between(K_range, gap_values - sk_values, gap_values + sk_values,
                          alpha=0.2, color='blue', label='± S_K')
        
        # 高亮最优 K
        if optimal_k is not None:
            ax.axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, 
                      label=f'Optimal K = {optimal_k}')
            ax.scatter([optimal_k], [gap_values[optimal_k-1]], 
                     color='red', s=200, marker='*', zorder=5)
        
        # 标记最大 Gap
        max_gap_k = np.argmax(gap_values) + 1
        max_gap_val = np.max(gap_values)
        ax.annotate(f'Max: {max_gap_k}', xy=(max_gap_k, max_gap_val), 
                  xytext=(max_gap_k, max_gap_val + 0.05),
                  arrowprops=dict(arrowstyle='->', color='green', lw=1.5),
                  fontsize=11, ha='center', color='green')
        
        ax.set_xlabel('K (聚类数)', fontsize=12)
        ax.set_ylabel('Gap(K)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   保存FGS曲线图: {save_path}")
        
        self.figures.append(fig)
        return fig
    
    def plot_convergence_curve(self, J_history, title="收敛曲线", 
                           save_path=None, log_scale=False):
        """
        绘制收敛曲线图
        
        参数:
            J_history (list or ndarray): 目标函数值历史
            title (str): 图表标题
            save_path (str, optional): 保存路径
            log_scale (bool): 是否使用对数坐标
        
        返回:
            fig: matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        iterations = range(1, len(J_history) + 1)
        
        ax.plot(iterations, J_history, 'b-', linewidth=2, marker='o', 
               markersize=4, label='J')
        
        # 标记最终值
        final_J = J_history[-1]
        ax.annotate(f'Final: {final_J:.4f}', 
                  xy=(iterations[-1], final_J),
                  xytext=(iterations[-1] * 0.7, final_J * 1.1),
                  arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                  fontsize=11, ha='center', color='red')
        
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('J (目标函数值)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        if log_scale:
            ax.set_yscale('log')
            ax.set_ylabel('J (log scale)', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"   保存收敛曲线图: {save_path}")
        
        self.figures.append(fig)
        return fig
    
    def close_all(self):
        """关闭所有图形"""
        for fig in self.figures:
            plt.close(fig)
        self.figures = []
    
    def show(self):
        """显示所有图形"""
        plt.show()


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_blobs
    
    print("=" * 60)
    print("可视化模块测试")
    print("=" * 60)
    
    # 生成测试数据
    X, y_true = make_blobs(n_samples=200, centers=4, n_features=2, 
                           cluster_std=0.8, random_state=42)
    
    # 创建可视化器
    viz = Visualizer()
    
    # 测试散点图
    print("\n[1] 测试聚类散点图...")
    viz.plot_clustering_scatter(X, y_true, title="测试聚类结果")
    
    # 测试 m(∅) 分布图
    print("\n[2] 测试m(∅)分布图...")
    m_empty = np.random.beta(2, 5, 200)
    viz.plot_m_empty_histogram(m_empty, threshold=0.3)
    
    # 测试特征权重图
    print("\n[3] 测试特征权重图...")
    weights = np.array([0.1, 0.3, 0.25, 0.2, 0.15])
    viz.plot_feature_weights(weights, feature_names=['F1', 'F2', 'F3', 'F4', 'F5'])
    
    # 测试 FGS 曲线
    print("\n[4] 测试FGS曲线图...")
    K_range = np.arange(2, 11)
    gap_values = np.array([0.1, 0.15, 0.25, 0.2, 0.18, 0.12, 0.1, 0.08, 0.07])
    sk_values = np.array([0.02, 0.03, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.01])
    viz.plot_fgs_curve(K_range, gap_values, sk_values, optimal_k=3)
    
    # 测试收敛曲线
    print("\n[5] 测试收敛曲线...")
    J_history = np.exp(-np.linspace(0, 5, 50)) + 0.1
    viz.plot_convergence_curve(J_history)
    
    print("\n所有图表已生成！")
    print("提示：在实际使用时，图表会显示在弹窗中")
    print("=" * 60)
