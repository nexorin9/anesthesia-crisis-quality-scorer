"""
Spo2特征提取器测试
"""
import pytest
import numpy as np
from datetime import datetime, timedelta
from src.models import VitalSignTimeSeries
from src.feature_extractors.spo2_extractor import Spo2FeatureExtractor


class TestSpo2FeatureExtractor:
    """Spo2特征提取器测试"""

    def setup_method(self):
        """创建测试数据"""
        self.extractor = Spo2FeatureExtractor()

        # 创建正常稳态数据
        self.normal_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="test_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        # 添加正常Spo2数据 (98% 附近波动)
        base_time = datetime(2024, 1, 1, 10, 0, 0)
        for i in range(60):
            ts = base_time + timedelta(seconds=i)
            spo2 = 98 + np.random.randn() * 0.5
            self.normal_ts.add_spo2(ts, spo2)

    def test_extract_drop_depth(self):
        """测试Spo2下降深度提取"""
        # 创建含危机的数据
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 正常基线阶段 (0-30秒) - Spo2 98%
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        # 危机阶段 (31-60秒): Spo2下降至85%
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 30) / 30
            spo2 = 98 - 13 * progress  # 从98降到85
            crisis_ts.add_spo2(ts, spo2)

        # 恢复阶段 (61-90秒)
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 60) / 30
            spo2 = 85 + 13 * progress  # 从85恢复到98
            crisis_ts.add_spo2(ts, spo2)

        result = self.extractor.extract_drop_depth(crisis_ts, 30, 60)
        assert result is not None
        assert result > 0
        assert result == pytest.approx(13, abs=1)  # 下降深度约13%

    def test_extract_recovery_curve_shape(self):
        """测试恢复曲线形态提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段 Spo2 98%
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        # 危机阶段: 下降到85%，最低点在中间
        for i in range(30, 45):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 30) / 15
            crisis_ts.add_spo2(ts, 98 - 13 * progress)  # 98 -> 85
        # 维持在85%直到危机结束
        for i in range(45, 75):  # 扩展到75以便有恢复数据
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 85)

        # 恢复阶段: 平滑恢复
        for i in range(75, 105):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 75) / 30
            crisis_ts.add_spo2(ts, 85 + 13 * progress)

        # 使用危机窗口30-75，最低点在45附近
        result = self.extractor.extract_recovery_curve_shape(crisis_ts, 30, 75)
        assert result is not None
        assert "slope" in result
        assert "smoothness" in result
        assert result["min_spo2"] == pytest.approx(85, abs=1)

    def test_extract_intervention_delay(self):
        """测试干预延迟提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段 Spo2 98%
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        # 危机阶段: 下降到94以下（触发警告阈值）
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 30) / 30
            spo2 = 98 - 5 * progress  # 从98降到93，低于警告阈值94
            crisis_ts.add_spo2(ts, spo2)

        # 恢复阶段
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        result = self.extractor.extract_intervention_delay(crisis_ts, 30, 60)
        assert result is not None
        assert result >= 0

    def test_extract_reoxygenation_rate(self):
        """测试复氧速率提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段 Spo2 98%
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        # 危机阶段: 快速下降至85%
        for i in range(30, 45):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 85)

        # 维持低谷
        for i in range(45, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 85)

        # 恢复阶段: 10秒内恢复
        for i in range(60, 70):
            ts = base_time + timedelta(seconds=i)
            progress = (i - 60) / 10
            crisis_ts.add_spo2(ts, 85 + 13 * progress)

        # 完成恢复
        for i in range(70, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        result = self.extractor.extract_reoxygenation_rate(crisis_ts, 30, 60)
        assert result is not None
        assert result > 0  # 复氧速率应为正

    def test_extract_all_features(self):
        """测试提取所有Spo2特征"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段 Spo2 98%
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        # 危机阶段
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 88)

        # 恢复阶段
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_spo2(ts, 98)

        features = self.extractor.extract_all_features(crisis_ts, 30, 60)

        assert "spo2_drop_depth" in features
        assert "spo2_recovery_slope" in features
        assert "spo2_recovery_smoothness" in features
        assert "spo2_intervention_delay" in features
        assert "spo2_reoxygenation_rate" in features

        # 检查下降深度有值
        assert features["spo2_drop_depth"] is not None
        assert features["spo2_drop_depth"] > 0

    def test_empty_data(self):
        """测试空数据处理"""
        empty_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="empty_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        result = self.extractor.extract_drop_depth(empty_ts, 0, 10)
        assert result is None

    def test_invalid_indices(self):
        """测试无效索引处理"""
        result = self.extractor.extract_drop_depth(self.normal_ts, 10, 5)
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])