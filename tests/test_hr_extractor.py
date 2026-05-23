"""
心率特征提取器测试
"""
import pytest
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import VitalSignTimeSeries
from src.feature_extractors.hr_extractor import HRFeatureExtractor


def create_test_timeseries():
    """创建测试用时序数据"""
    ts = VitalSignTimeSeries(
        patient_id="test_patient",
        session_id="test_session",
        start_time=datetime.now(),
        end_time=datetime.now() + timedelta(minutes=30)
    )

    base_time = datetime.now()

    # 生成30分钟数据，每5秒一个点 = 360个点
    # 正常基线：心率 75
    for i in range(360):
        t = base_time + timedelta(seconds=i * 5)

        if i < 120:
            # 正常期：心率 75 ± 3
            hr = 75 + (hash(str(i)) % 10 - 5) * 0.3
        elif i < 150:
            # 危机发展期：心率上升
            progress = (i - 120) / 30
            hr = 75 + 30 * progress + (hash(str(i)) % 10 - 5) * 0.5
        elif i < 210:
            # 危机持续期：心率维持高位
            hr = 105 + (hash(str(i)) % 10 - 5) * 0.5
        else:
            # 恢复期：心率逐渐回落
            progress = (i - 210) / 150
            hr = 105 - 30 * progress + (hash(str(i)) % 10 - 5) * 0.3
            if hr < 75:
                hr = 75 + (hash(str(i)) % 5) * 0.3

        ts.add_heart_rate(t, hr)

    return ts, base_time


def test_extract_recovery_speed():
    """测试心率恢复速度提取"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    # 危机窗口：索引120-210
    recovery_speed = extractor.extract_recovery_speed(ts, 120, 210)

    assert recovery_speed is not None
    assert recovery_speed > 0
    assert recovery_speed < 900  # 不应该超过15分钟


def test_extract_overshoot_ratio():
    """测试心率超调量提取"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    # 危机窗口：索引120-210
    overshoot = extractor.extract_overshoot_ratio(ts, 120, 210)

    assert overshoot is not None
    assert overshoot > 1.0  # 超调应该大于1


def test_extract_oscillation_count():
    """测试心率振荡次数提取"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    # 危机窗口：索引120-210
    oscillations = extractor.extract_oscillation_count(ts, 120, 210)

    assert oscillations is not None
    assert oscillations >= 0


def test_extract_stabilization_time():
    """测试心率稳定时间提取"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    # 危机窗口：索引120-210
    stab_time = extractor.extract_stabilization_time(ts, 120, 210)

    assert stab_time is not None
    assert stab_time > 0


def test_extract_all_features():
    """测试提取所有心率特征"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    features = extractor.extract_all_features(ts, 120, 210)

    assert "hr_recovery_speed" in features
    assert "hr_overshoot_ratio" in features
    assert "hr_oscillation_count" in features
    assert "hr_stabilization_time" in features

    # 检查所有特征都有值
    for key, value in features.items():
        if value is not None:
            assert value >= 0


def test_invalid_window():
    """测试无效窗口处理"""
    ts, base_time = create_test_timeseries()
    extractor = HRFeatureExtractor()

    # 无效窗口
    features = extractor.extract_all_features(ts, 500, 100)

    # 应该返回None值
    for value in features.values():
        if value is not None:
            assert value >= 0


if __name__ == "__main__":
    test_extract_recovery_speed()
    test_extract_overshoot_ratio()
    test_extract_oscillation_count()
    test_extract_stabilization_time()
    test_extract_all_features()
    test_invalid_window()
    print("All HR extractor tests passed!")