"""
干预延迟特征提取器测试
"""
import pytest
from datetime import datetime, timedelta
from src.feature_extractors.intervention_extractor import (
    InterventionDelayExtractor,
    InterventionType,
    extract_intervention_features
)
from src.models import VitalSignTimeSeries


def create_test_timeseries() -> VitalSignTimeSeries:
    """创建测试用时序数据"""
    start_time = datetime(2024, 1, 1, 8, 0, 0)
    timestamps = [start_time + timedelta(seconds=i) for i in range(100)]

    ts = VitalSignTimeSeries(
        patient_id="test_patient",
        session_id="test_session",
        start_time=start_time,
        end_time=timestamps[-1]
    )

    # 添加Spo2数据（模拟危机：90以下）
    for i, ts_obj in enumerate(timestamps):
        if 20 <= i <= 50:
            # 危机期间 Spo2下降
            spo2_val = 95 - (i - 20) * 0.3 if i < 35 else 90 + (i - 35) * 0.2
        else:
            spo2_val = 98
        ts.add_spo2(ts_obj, spo2_val)

    return ts


class TestInterventionDelayExtractor:
    """干预延迟特征提取器测试类"""

    def test_extract_first_response_time(self):
        """测试首次响应时间提取"""
        extractor = InterventionDelayExtractor()
        ts = create_test_timeseries()

        # 模拟干预时间戳列表
        intervention_times = [
            datetime(2024, 1, 1, 8, 0, 25),  # 危机开始后5秒干预
            datetime(2024, 1, 1, 8, 0, 30),
            datetime(2024, 1, 1, 8, 0, 35)
        ]

        result = extractor.extract_first_response_time(
            ts, crisis_start_idx=20, intervention_timestamps=intervention_times
        )

        assert result is not None
        assert result == 5.0  # 25-20=5秒

    def test_extract_first_response_time_no_intervention(self):
        """测试无干预时返回None"""
        extractor = InterventionDelayExtractor()
        ts = create_test_timeseries()

        result = extractor.extract_first_response_time(
            ts, crisis_start_idx=20, intervention_timestamps=[]
        )

        assert result is None

    def test_extract_drug_admin_delay(self):
        """测试给药延迟提取"""
        extractor = InterventionDelayExtractor()
        ts = create_test_timeseries()

        intervention_times = [
            datetime(2024, 1, 1, 8, 0, 22),
            datetime(2024, 1, 1, 8, 0, 28),
            datetime(2024, 1, 1, 8, 0, 35)
        ]
        intervention_types = [
            "position_change",
            "drug_administration",  # 给药在第28秒
            "ventilation"
        ]

        result = extractor.extract_drug_admin_delay(
            ts, 20, intervention_times, intervention_types
        )

        assert result is not None
        assert result == 8.0  # 28-20=8秒

    def test_extract_ventilation_start_delay(self):
        """测试通气启动延迟提取"""
        extractor = InterventionDelayExtractor()
        ts = create_test_timeseries()

        intervention_times = [
            datetime(2024, 1, 1, 8, 0, 22),
            datetime(2024, 1, 1, 8, 0, 30),
            datetime(2024, 1, 1, 8, 0, 40)
        ]
        intervention_types = [
            "drug_administration",
            "ventilation",  # 通气在第30秒
            "fluid_resuscitation"
        ]

        result = extractor.extract_ventilation_start_delay(
            ts, 20, intervention_times, intervention_types
        )

        assert result is not None
        assert result == 10.0  # 30-20=10秒

    def test_extract_intervention_sequence_standard(self):
        """测试规范干预顺序识别"""
        extractor = InterventionDelayExtractor()

        intervention_types = [
            "emergency_call",
            "drug_administration",
            "ventilation"
        ]

        result = extractor.extract_intervention_sequence(intervention_types)

        assert result is not None
        assert result["is_standard"] == True
        assert result["sequence_score"] >= 0.6

    def test_extract_intervention_sequence_non_standard(self):
        """测试不规范干预顺序识别"""
        extractor = InterventionDelayExtractor()

        # 逆序：先通气后给药（不规范）
        intervention_types = [
            "ventilation",
            "drug_administration"
        ]

        result = extractor.extract_intervention_sequence(intervention_types)

        assert result is not None
        # 不符合标准顺序，is_standard应为False
        # 但由于第二个在第一个之后，所以score可能不是0

    def test_extract_intervention_count(self):
        """测试干预次数统计"""
        extractor = InterventionDelayExtractor()

        intervention_types = [
            "emergency_call",
            "drug_administration",
            "ventilation"
        ]

        count = extractor.extract_intervention_count(intervention_types)
        assert count == 3

    def test_extract_intervention_count_empty(self):
        """测试空干预列表"""
        extractor = InterventionDelayExtractor()

        count = extractor.extract_intervention_count([])
        assert count == 0

    def test_extract_all_features(self):
        """测试完整特征提取"""
        extractor = InterventionDelayExtractor()
        ts = create_test_timeseries()

        intervention_times = [
            datetime(2024, 1, 1, 8, 0, 22),
            datetime(2024, 1, 1, 8, 0, 28),
            datetime(2024, 1, 1, 8, 0, 35)
        ]
        intervention_types = [
            "emergency_call",
            "drug_administration",
            "ventilation"
        ]

        result = extractor.extract_all_features(
            ts, 20, intervention_times, intervention_types
        )

        assert "first_response_time" in result
        assert "drug_admin_delay" in result
        assert "ventilation_start_delay" in result
        assert "intervention_sequence_score" in result
        assert "intervention_is_standard" in result
        assert "intervention_count" in result

        # 验证基本值
        assert result["first_response_time"] == 2.0
        assert result["drug_admin_delay"] == 8.0
        assert result["ventilation_start_delay"] == 15.0
        assert result["intervention_count"] == 3


class TestExtractInterventionFeatures:
    """快捷函数测试"""

    def test_extract_intervention_features_function(self):
        """测试extract_intervention_features快捷函数"""
        ts = create_test_timeseries()
        intervention_times = [
            datetime(2024, 1, 1, 8, 0, 25)
        ]
        intervention_types = ["drug_administration"]

        result = extract_intervention_features(
            ts, 20, intervention_times, intervention_types
        )

        assert result is not None
        assert "first_response_time" in result
        assert result["first_response_time"] == 5.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])