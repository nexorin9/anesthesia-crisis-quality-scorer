"""
特征向量构建器测试
"""
import pytest
import numpy as np
from src.feature_vector import FeatureVectorBuilder


class TestFeatureVectorBuilder:
    """特征向量构建器测试类"""

    def setup_method(self):
        """测试前设置"""
        self.builder = FeatureVectorBuilder()

    def test_build_feature_vector_basic(self):
        """测试基本特征向量构建"""
        hr_features = {
            "hr_recovery_speed": 45.0,
            "hr_overshoot_ratio": 1.3,
            "hr_oscillation_count": 2,
            "hr_stabilization_time": 120.0,
        }
        bp_features = {
            "bp_recovery_speed": 60.0,
            "bp_overshoot_ratio": 1.2,
            "bp_oscillation_count": 1,
            "map_recovery_time": 90.0,
        }
        spo2_features = {
            "spo2_drop_depth": 8.0,
            "spo2_recovery_slope": 0.5,
            "spo2_recovery_smoothness": 0.3,
            "spo2_intervention_delay": 30.0,
            "reoxygenation_rate": 0.2,
        }
        intervention_features = {
            "first_response_time": 25.0,
            "drug_admin_delay": 35.0,
            "ventilation_start_delay": 60.0,
            "intervention_sequence_score": 0.8,
            "intervention_is_standard": 1.0,
            "intervention_count": 4,
        }

        vector = self.builder.build_feature_vector(
            hr_features, bp_features, spo2_features, intervention_features
        )

        assert isinstance(vector, np.ndarray)
        assert len(vector) == len(self.builder.FEATURE_NAMES)
        # 检查第一个特征 hr_recovery_speed
        assert vector[0] == 45.0

    def test_build_feature_vector_with_missing(self):
        """测试含缺失值的特征向量构建"""
        hr_features = {
            "hr_recovery_speed": 45.0,
            "hr_overshoot_ratio": None,  # 缺失
        }
        bp_features = {}
        spo2_features = {}
        intervention_features = {}

        vector = self.builder.build_feature_vector(
            hr_features, bp_features, spo2_features, intervention_features
        )

        assert vector[0] == 45.0  # 有值
        assert vector[1] == self.builder.missing_value_placeholder  # 缺失值

    def test_handle_missing_features_mean(self):
        """测试缺失值填充策略 - mean"""
        vector = np.array([1.0, -999.0, 3.0, -999.0, 5.0])
        result = self.builder.handle_missing_features(vector, strategy="mean")

        assert result[0] == 1.0
        assert result[1] == 3.0  # (1+3+5)/3 = 3
        assert result[2] == 3.0
        assert result[3] == 3.0  # 填充均值
        assert result[4] == 5.0

    def test_handle_missing_features_zero(self):
        """测试缺失值填充策略 - zero"""
        vector = np.array([1.0, -999.0, 3.0])
        result = self.builder.handle_missing_features(vector, strategy="zero")

        assert result[0] == 1.0
        assert result[1] == 0.0  # 填充为 0
        assert result[2] == 3.0

    def test_validate_feature_vector(self):
        """测试特征向量验证"""
        # 正常向量
        valid_vector = np.array([45.0, 1.3, 2, 120.0, 60.0, 1.2, 1, 90.0,
                                 8.0, 0.5, 0.3, 30.0, 0.2, 25.0, 35.0, 60.0, 0.8, 1.0, 4])
        is_valid, warnings = self.builder.validate_feature_vector(valid_vector)
        assert is_valid
        assert len(warnings) == 0

        # 缺失值过多的向量
        bad_vector = np.array([-999.0] * 15 + [1.0, 2.0, 3.0, 4.0])
        is_valid, warnings = self.builder.validate_feature_vector(bad_vector)
        assert not is_valid
        assert len(warnings) > 0

    def test_get_feature_names(self):
        """测试获取特征名称列表"""
        names = self.builder.get_feature_names()
        assert isinstance(names, list)
        assert len(names) == len(self.builder.FEATURE_NAMES)
        assert "hr_recovery_speed" in names
        assert "spo2_drop_depth" in names

    def test_vector_to_dict(self):
        """测试向量转字典"""
        vector = np.array([45.0, 1.3, 2.0])
        result = self.builder.vector_to_dict(vector, include_names=True)

        assert isinstance(result, dict)
        assert "hr_recovery_speed" in result
        assert result["hr_recovery_speed"] == 45.0

    def test_build_from_crisis_event_mock(self):
        """测试从 CrisisEvent 构建向量（使用模拟数据）"""
        from src.models import CrisisEvent, CrisisSeverity
        from datetime import datetime

        event = CrisisEvent(
            session_id="test_session",
            crisis_id="crisis_001",
            start_time=datetime.now(),
            severity=CrisisSeverity.MODERATE,
            hr_recovery_speed=45.0,
            hr_overshoot_ratio=1.3,
        )

        vector = self.builder.build_from_crisis_event(event)
        assert isinstance(vector, np.ndarray)
        assert len(vector) == len(self.builder.FEATURE_NAMES)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])