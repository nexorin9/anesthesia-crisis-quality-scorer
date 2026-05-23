"""
测试无监督聚类引擎
"""
import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.clustering_engine import QualityClusterEngine, create_cluster_engine


class TestQualityClusterEngine:
    """测试聚类引擎"""

    def setup_method(self):
        """每个测试前创建新引擎"""
        self.engine = QualityClusterEngine(n_clusters=3, random_state=42)

    def test_initialization(self):
        """测试初始化"""
        assert self.engine.n_clusters == 3
        assert self.engine.random_state == 42
        assert not self.engine.is_trained

    def test_train_clustering_model(self):
        """测试模型训练"""
        # 生成模拟数据：3个簇，每簇5个样本，4个特征
        X = np.random.randn(15, 4)

        self.engine.train_clustering_model(X)

        assert self.engine.is_trained
        assert self.engine.cluster_labels_ is not None
        assert self.engine.cluster_labels_.shape == (15,)
        assert self.engine.cluster_centers_ is not None
        assert self.engine.cluster_centers_.shape == (3, 4)

    def test_assign_quality_label(self):
        """测试质量标签分配"""
        X = np.random.randn(30, 4)
        self.engine.train_clustering_model(X)

        labels = self.engine.get_all_labels()
        assert len(labels) == 3
        assert set(labels) == {"优", "良", "差"} or set(labels).issubset({"优", "良", "差"})

    def test_predict(self):
        """测试预测"""
        # 训练数据
        X_train = np.random.randn(20, 4)
        self.engine.train_clustering_model(X_train)

        # 测试数据
        X_test = np.random.randn(5, 4)
        predictions = self.engine.predict(X_test)

        assert len(predictions) == 5
        assert all(label in {"优", "良", "差"} for label in predictions)

    def test_compute_cluster_statistics(self):
        """测试聚类统计"""
        X = np.random.randn(30, 4)
        self.engine.train_clustering_model(X)

        stats = self.engine.compute_cluster_statistics(X)

        assert len(stats) == 3
        for stat in stats:
            assert "cluster_id" in stat
            assert "quality_label" in stat
            assert "size" in stat
            assert "feature_means" in stat
            assert "center" in stat

    def test_find_optimal_k(self):
        """测试肘部法则确定最优K"""
        X = np.random.randn(50, 4)

        optimal_k = self.engine.find_optimal_k(X)
        assert optimal_k >= 2
        assert optimal_k <= 5

    def test_get_cluster_quality_distribution(self):
        """测试质量分布统计"""
        X = np.random.randn(30, 4)
        self.engine.train_clustering_model(X)

        distribution = self.engine.get_cluster_quality_distribution()

        assert isinstance(distribution, dict)
        assert sum(distribution.values()) == 30

    def test_update_model(self):
        """测试模型更新"""
        X1 = np.random.randn(10, 4)
        self.engine.train_clustering_model(X1)

        labels1 = self.engine.cluster_labels_.copy()

        X2 = np.random.randn(10, 4)
        self.engine.update_model(X2)

        assert not np.array_equal(self.engine.cluster_labels_, labels1)

    def test_untrained_predict_raises(self):
        """测试未训练模型预测会抛异常"""
        X = np.random.randn(5, 4)

        with pytest.raises(ValueError, match="not trained"):
            self.engine.predict(X)

    def test_create_cluster_engine_factory(self):
        """测试工厂函数"""
        engine = create_cluster_engine(n_clusters=2)
        assert engine.n_clusters == 2


class TestClusteringEdgeCases:
    """边界情况测试"""

    def test_small_dataset(self):
        """测试小数据集"""
        engine = QualityClusterEngine(n_clusters=2, random_state=42)
        X = np.random.randn(4, 3)

        engine.train_clustering_model(X)
        assert engine.is_trained

        predictions = engine.predict(X)
        assert len(predictions) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])