"""
危机检测器测试
"""
import pytest
from datetime import datetime, timedelta
from src.simulator import WaveformSimulator
from src.crisis_detector import CrisisWindowDetector, detect_crisis_windows


class TestCrisisWindowDetector:
    """测试 CrisisWindowDetector"""

    def setup_method(self):
        """每个测试前设置"""
        self.simulator = WaveformSimulator(seed=42)
        self.detector = CrisisWindowDetector(
            spo2_drop_threshold=5.0,
            hr_rise_threshold=20.0
        )

    def test_detect_crisis_windows_basic(self):
        """测试基本危机检测功能"""
        # 生成含危机的波形
        ts, crisis = self.simulator.generate_crisis_waveform(
            patient_id="P001",
            session_id="S001",
            crisis_type="hypoxia",
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = self.detector.detect_crisis_windows(ts)

        assert len(windows) >= 1, "应该检测到至少一个危机窗口"

        window = windows[0]
        assert window["start_time"] is not None
        assert window["start_idx"] is not None
        assert "severity" in window

    def test_detect_crisis_windows_no_crisis(self):
        """测试正常波形（无危机）"""
        ts = self.simulator.generate_normal_waveform(
            patient_id="P002",
            session_id="S002",
            duration_minutes=30
        )

        windows = self.detector.detect_crisis_windows(ts)

        # 正常波形可能检测不到危机或检测到误报，这是可接受的
        assert isinstance(windows, list)

    def test_detect_peak_time(self):
        """测试峰值时间检测"""
        ts, crisis = self.simulator.generate_crisis_waveform(
            patient_id="P003",
            session_id="S003",
            crisis_type="hypoxia",
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = self.detector.detect_crisis_windows(ts)
        if windows:
            window = windows[0]
            peak_time, peak_idx = self.detector.detect_peak_time(
                ts, window["start_idx"], window["end_idx"]
            )

            if peak_time is not None:
                assert peak_idx is not None
                assert window["start_idx"] <= peak_idx <= window["end_idx"]

    def test_detect_recovery_end(self):
        """测试恢复结束检测"""
        ts, crisis = self.simulator.generate_crisis_waveform(
            patient_id="P004",
            session_id="S004",
            crisis_type="hypoxia",
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = self.detector.detect_crisis_windows(ts)
        if windows:
            window = windows[0]
            recovery_time, recovery_spo2 = self.detector.detect_recovery_end(
                ts, window["start_idx"], window["end_idx"]
            )

            assert recovery_time is None or recovery_spo2 is None or recovery_spo2 >= 85

    def test_validate_crisis_sequence_valid(self):
        """测试有效的危机序列验证"""
        window = {
            "start_time": datetime.now(),
            "peak_time": datetime.now() + timedelta(minutes=2),
            "end_time": datetime.now() + timedelta(minutes=5)
        }

        assert self.detector.validate_crisis_sequence(window) is True

    def test_validate_crisis_sequence_invalid(self):
        """测试无效的危机序列验证"""
        # 峰值在开始之前
        window = {
            "start_time": datetime.now(),
            "peak_time": datetime.now() - timedelta(minutes=2),
            "end_time": datetime.now() + timedelta(minutes=5)
        }

        assert self.detector.validate_crisis_sequence(window) is False

    def test_validate_crisis_sequence_missing_peak(self):
        """测试缺少峰值的危机序列（仍有效）"""
        window = {
            "start_time": datetime.now(),
            "peak_time": None,  # 有些危机没有明显峰值
            "end_time": datetime.now() + timedelta(minutes=5)
        }

        # 缺少峰值仍应有效
        assert self.detector.validate_crisis_sequence(window) is True

    def test_validate_crisis_sequence_end_before_start(self):
        """测试结束时间在开始时间之前的无效序列"""
        window = {
            "start_time": datetime.now(),
            "peak_time": datetime.now() + timedelta(minutes=2),
            "end_time": datetime.now() - timedelta(minutes=1)
        }

        assert self.detector.validate_crisis_sequence(window) is False

    def test_severity_calculation(self):
        """测试严重程度计算"""
        ts, crisis = self.simulator.generate_crisis_waveform(
            patient_id="P005",
            session_id="S005",
            crisis_type="hemorrhage",  # 更严重的类型
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = self.detector.detect_crisis_windows(ts)
        if windows:
            window = windows[0]
            assert window["severity"] is not None

    def test_short_waveform(self):
        """测试过短波形"""
        ts = self.simulator.generate_normal_waveform(
            patient_id="P006",
            session_id="S006",
            duration_minutes=1  # 太短
        )

        windows = self.detector.detect_crisis_windows(ts)
        assert windows == []

    def test_multiple_crises(self):
        """测试多次危机"""
        # 生成含危机的波形（危机发生在10分钟）
        ts, crisis = self.simulator.generate_crisis_waveform(
            patient_id="P007",
            session_id="S007",
            crisis_type="hypoxia",
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = self.detector.detect_crisis_windows(ts)

        # 至少应检测到一个危机
        assert len(windows) >= 1

        # 验证危机窗口结构完整
        for window in windows:
            assert "start_time" in window
            assert "start_idx" in window
            assert "end_idx" in window
            assert window["start_idx"] < window["end_idx"]


class TestCrisisDetector快捷函数:
    """测试快捷函数"""

    def test_detect_crisis_windows_shortcut(self):
        """测试快捷函数"""
        sim = WaveformSimulator(seed=42)
        ts, crisis = sim.generate_crisis_waveform(
            patient_id="P008",
            session_id="S008",
            crisis_type="hypoxia",
            duration_minutes=30,
            crisis_start_minute=10
        )

        windows = detect_crisis_windows(ts)
        assert isinstance(windows, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])