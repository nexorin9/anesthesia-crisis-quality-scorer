"""
无监督聚类引擎 - 将危机处理质量分为「优/良/差」三档
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional


class QualityClusterEngine:
    """危机处理质量聚类引擎"""

    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model: Optional[KMeans] = None
        self.cluster_centers_: Optional[np.ndarray] = None
        self.cluster_labels_: Optional[np.ndarray] = None
        self.is_trained = False

    def find_optimal_k(self, X: np.ndarray, k_range: range = None) -> int:
        """
        使用肘部法则确定最优聚类数
        :param X: 特征矩阵 (n_samples, n_features)
        :param k_range: 测试的K值范围，默认 1-6
        :return: 最优K值
        """
        if k_range is None:
            k_range = range(1, min(7, len(X)))

        inertias = []
        for k in k_range:
            if k == 1:
                inertias.append(float('inf'))
                continue
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)

        # 计算一阶差分，寻找拐点
        if len(inertias) < 2:
            return 2

        diffs = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]
        # 找到下降幅度显著变小的点
        for i in range(len(diffs) - 1):
            if diffs[i] > 0 and diffs[i+1] < diffs[i] * 0.5:
                return list(k_range)[i+1]

        # 默认返回3
        return min(3, len(X))

    def train_clustering_model(self, X: np.ndarray) -> 'QualityClusterEngine':
        """
        训练 KMeans 聚类模型
        :param X: 特征矩阵 (n_samples, n_features)
        :return: self
        """
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)

        # 训练模型
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        self.cluster_labels_ = self.model.fit_predict(X_scaled)
        self.cluster_centers_ = self.model.cluster_centers_

        self.is_trained = True
        return self

    def assign_quality_label(self, cluster_id: int) -> str:
        """
        将聚类结果映射为「优/良/差」标签
        基于聚类中心与理想点（各特征高分）的距离
        :param cluster_id: 聚类编号
        :return: 质量标签
        """
        if not self.is_trained or self.cluster_centers_ is None:
            raise ValueError("Model not trained yet. Call train_clustering_model first.")

        # 计算每个聚类中心与理想点(原点，距离越近质量越差)的距离
        # 在标准化空间中，理想点是各维度的高分
        distances = np.linalg.norm(self.cluster_centers_, axis=1)

        # 按距离排序：距离大的 = 质量越好（中心更远离原点）
        sorted_clusters = np.argsort(distances)[::-1]  # 降序

        # 构建聚类ID到标签的映射
        quality_mapping = {
            sorted_clusters[0]: "优",
            sorted_clusters[1]: "良" if self.n_clusters >= 2 else "差",
        }
        if self.n_clusters >= 3:
            quality_mapping[sorted_clusters[2]] = "差"

        return quality_mapping.get(cluster_id, "良")

    def get_all_labels(self) -> List[str]:
        """
        获取所有聚类的标签
        :return: 标签列表
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet.")
        return [self.assign_quality_label(i) for i in range(self.n_clusters)]

    def compute_cluster_statistics(self, X: np.ndarray) -> List[Dict]:
        """
        计算每个聚类的统计信息
        :param X: 特征矩阵
        :return: 每个聚类的统计信息
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet.")

        stats = []
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels_ == cluster_id
            cluster_samples = X[mask]

            stat = {
                "cluster_id": int(cluster_id),
                "quality_label": self.assign_quality_label(cluster_id),
                "size": int(np.sum(mask)),
                "feature_means": cluster_samples.mean(axis=0).tolist() if len(cluster_samples) > 0 else [],
                "feature_stds": cluster_samples.std(axis=0).tolist() if len(cluster_samples) > 0 else [],
                "center": self.cluster_centers_[cluster_id].tolist(),
            }
            stats.append(stat)

        return stats

    def predict(self, X: np.ndarray) -> List[str]:
        """
        预测新样本的质量标签
        :param X: 特征矩阵 (n_samples, n_features)
        :return: 质量标签列表
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet.")

        X_scaled = self.scaler.transform(X)
        labels = self.model.predict(X_scaled)
        return [self.assign_quality_label(l) for l in labels]

    def update_model(self, X: np.ndarray) -> 'QualityClusterEngine':
        """
        支持增量更新模型（简单实现：重新训练）
        :param X: 新增特征矩阵
        :return: self
        """
        return self.train_clustering_model(X)

    def get_cluster_quality_distribution(self) -> Dict[str, int]:
        """
        获取各质量等级的样本分布
        :return: {质量等级: 数量}
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet.")

        labels = self.get_all_labels()
        distribution = {label: 0 for label in set(labels)}

        for cluster_id in self.cluster_labels_:
            label = self.assign_quality_label(cluster_id)
            distribution[label] += 1

        return distribution


def create_cluster_engine(n_clusters: int = 3) -> QualityClusterEngine:
    """工厂函数：创建聚类引擎"""
    return QualityClusterEngine(n_clusters=n_clusters)