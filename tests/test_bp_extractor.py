"""
血压特征提取器测试
"""
import pytest
import numpy as np
from datetime import datetime, timedelta
from src.models import VitalSignTimeSeries
from src.feature_extractors.bp_extractor import BPFeatureExtractor


class TestBPFeatureExtractor:
    """血压特征提取器测试"""

    def setup_method(self):
        """创建测试数据"""
        self.extractor = BPFeatureExtractor()

        # 创建正常稳态数据
        self.normal_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="test_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        # 添加正常血压数据 (120/80 附近波动)
        base_time = datetime(2024, 1, 1, 10, 0, 0)
        for i in range(60):
            ts = base_time + timedelta(seconds=i)
            sys_bp = 120 + np.random.randn() * 5
            dia_bp = 80 + np.random.randn() * 3
            self.normal_ts.add_blood_pressure(ts, sys_bp, dia_bp)

    def test_extract_recovery_speed(self):
        """测试血压恢复速度提取"""
        # 创建含危机的数据
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 正常基线阶段 (0-30秒)
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 120, 80)

        # 危机阶段 (31-60秒): 血压骤升
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 160, 100)

        # 恢复阶段 (61-90秒)
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 125, 82)

        result = self.extractor.extract_recovery_speed(crisis_ts, 30, 60)
        assert result is not None
        assert result > 0

    def test_extract_overshoot_ratio(self):
        """测试血压超调量提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 120, 80)

        # 危机阶段: 血压峰值 180
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 180, 110)

        # 恢复阶段
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 125, 82)

        result = self.extractor.extract_overshoot_ratio(crisis_ts, 30, 60)
        assert result is not None
        assert result > 1.0  # 超调量应大于1

    def test_extract_oscillation_count(self):
        """测试血压振荡次数提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 120, 80)

        # 危机+恢复阶段（带振荡）
        for i in range(30, 90):
            ts = base_time + timedelta(seconds=i)
            # 衰减振荡: 150 -> 115 -> 135 -> 122 -> 128 -> 120
            oscillation = 30 * np.exp(-(i - 30) / 20) * np.cos(0.3 * (i - 30))
            crisis_ts.add_blood_pressure(ts, 120 + oscillation, 80 + oscillation * 0.5)

        result = self.extractor.extract_oscillation_count(crisis_ts, 30, 90)
        assert result is not None
        assert isinstance(result, int)

    def test_extract_map_recovery_time(self):
        """测试MAP恢复时间提取"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段 MAP ≈ (120 + 2*80)/3 = 93.33
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 120, 80)

        # 危机阶段 MAP ≈ (160 + 2*100)/3 = 120
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 160, 100)

        # 恢复阶段 MAP ≈ 回归 93.33
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 122, 82)

        result = self.extractor.extract_mean_arterial_pressure_recovery(crisis_ts, 30, 60)
        assert result is not None
        assert result > 0

    def test_extract_all_features(self):
        """测试提取所有血压特征"""
        crisis_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="crisis_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        base_time = datetime(2024, 1, 1, 10, 0, 0)

        # 基线阶段
        for i in range(30):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 120, 80)

        # 危机阶段
        for i in range(30, 60):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 160, 100)

        # 恢复阶段
        for i in range(60, 90):
            ts = base_time + timedelta(seconds=i)
            crisis_ts.add_blood_pressure(ts, 122, 82)

        features = self.extractor.extract_all_features(crisis_ts, 30, 60)

        assert "bp_recovery_speed" in features
        assert "bp_overshoot_ratio" in features
        assert "bp_oscillation_count" in features
        assert "map_recovery_time" in features

    def test_empty_data(self):
        """测试空数据处理"""
        empty_ts = VitalSignTimeSeries(
            patient_id="test_patient",
            session_id="empty_session",
            start_time=datetime(2024, 1, 1, 10, 0, 0),
            end_time=datetime(2024, 1, 1, 10, 30, 0)
        )

        result = self.extractor.extract_recovery_speed(empty_ts, 0, 10)
        assert result is None

    def test_invalid_indices(self):
        """测试无效索引处理"""
        result = self.extractor.extract_recovery_speed(self.normal_ts, 10, 5)
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])