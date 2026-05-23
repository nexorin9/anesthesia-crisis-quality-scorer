"""
危机窗口检测引擎：从监护仪波形时序中自动识别危机时间窗口
"""
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Dict, Any
from .models import VitalSignTimeSeries, CrisisEvent, CrisisSeverity


class CrisisWindowDetector:
    """危机窗口检测器"""

    def __init__(
        self,
        spo2_drop_threshold: float = 5.0,
        hr_rise_threshold: float = 20.0,
        stability_window_seconds: int = 60,
        baseline_window_seconds: int = 180
    ):
        """
        初始化检测器

        Args:
            spo2_drop_threshold: SpO2下降阈值（相对于基线）
            hr_rise_threshold: 心率上升阈值（相对于基线）
            stability_window_seconds: 稳态判定窗口（秒）
            baseline_window_seconds: 基线计算窗口（秒）
        """
        self.spo2_drop_threshold = spo2_drop_threshold
        self.hr_rise_threshold = hr_rise_threshold
        self.stability_window_seconds = stability_window_seconds
        self.baseline_window_seconds = baseline_window_seconds

    def detect_crisis_windows(
        self, ts: VitalSignTimeSeries
    ) -> List[Dict[str, Any]]:
        """
        从 Spo2 下降识别危机开始时间点

        Args:
            ts: 生命体征时序数据

        Returns:
            危机窗口列表，每个窗口包含 start_time, peak_time, end_time
        """
        if not ts.spo2 or len(ts.spo2) < 10:
            return []

        # 计算 SpO2 基线（危机前稳态均值）
        baseline_spo2 = self._calculate_baseline(ts.spo2, ts.spo2_timestamps)
        if baseline_spo2 is None:
            return []

        # 寻找 SpO2 显著下降点
        crisis_windows = []
        in_crisis = False
        crisis_start_idx = None
        crisis_start_time = None

        spo2_array = np.array(ts.spo2)
        timestamps = ts.spo2_timestamps

        for i, (spo2, ts_dt) in enumerate(zip(ts.spo2, timestamps)):
            drop = baseline_spo2 - spo2

            if not in_crisis and drop >= self.spo2_drop_threshold:
                # 危机开始
                in_crisis = True
                crisis_start_idx = i
                crisis_start_time = ts_dt
            elif in_crisis and drop < self.spo2_drop_threshold * 0.3:
                # 危机可能结束，需要检查恢复稳态
                if self._check_stability(ts.spo2, ts.spo2_timestamps, i, len(ts.spo2)):
                    crisis_end_idx = i
                    crisis_end_time = ts_dt

                    window = self._build_crisis_window(
                        ts, crisis_start_idx, crisis_start_time, crisis_end_idx, crisis_end_time
                    )
                    if window:
                        crisis_windows.append(window)

                    in_crisis = False
                    crisis_start_idx = None
                    crisis_start_time = None

        # 如果最后仍在危机中，尝试闭合
        if in_crisis and crisis_start_idx is not None:
            crisis_end_idx = len(ts.spo2) - 1
            crisis_end_time = timestamps[-1]
            window = self._build_crisis_window(
                ts, crisis_start_idx, crisis_start_time, crisis_end_idx, crisis_end_time
            )
            if window:
                crisis_windows.append(window)

        return crisis_windows

    def detect_peak_time(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Tuple[Optional[datetime], Optional[int]]:
        """
        从心率峰值识别危机顶点

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            (峰值时间, 峰值索引)
        """
        if not ts.heart_rate or crisis_end_idx <= crisis_start_idx:
            return None, None

        hr_slice = ts.heart_rate[crisis_start_idx:crisis_end_idx + 1]
        if not hr_slice:
            return None, None

        peak_idx = np.argmax(np.array(hr_slice))
        actual_idx = crisis_start_idx + peak_idx

        if ts.heart_rate_timestamps and actual_idx < len(ts.heart_rate_timestamps):
            return ts.heart_rate_timestamps[actual_idx], actual_idx

        return None, None

    def detect_recovery_end(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Tuple[Optional[datetime], Optional[float]]:
        """
        从 SpO2 恢复稳态识别危机结束

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            (恢复结束时间, 恢复后SpO2值)
        """
        if not ts.spo2 or crisis_end_idx <= crisis_start_idx:
            return None, None

        # 找危机期间的最低 SpO2
        crisis_spo2 = ts.spo2[crisis_start_idx:crisis_end_idx + 1]
        if not crisis_spo2:
            return None, None

        min_spo2 = min(crisis_spo2)
        min_idx = np.argmin(np.array(crisis_spo2)) + crisis_start_idx

        # 从最低点后寻找恢复稳态
        recovery_start_idx = min_idx + 1
        if recovery_start_idx >= len(ts.spo2):
            return None, None

        # 检查恢复是否稳定
        for i in range(recovery_start_idx, len(ts.spo2)):
            if self._check_stability(ts.spo2, ts.spo2_timestamps, i, len(ts.spo2)):
                recovery_end_time = ts.spo2_timestamps[i]
                recovery_spo2 = ts.spo2[i]
                return recovery_end_time, recovery_spo2

        # 如果没找到稳态点，使用最后一个点
        return ts.spo2_timestamps[-1], ts.spo2[-1]

    def validate_crisis_sequence(
        self, window: Dict[str, Any]
    ) -> bool:
        """
        验证危机序列完整性（开始→峰值→恢复）

        Args:
            window: 危机窗口

        Returns:
            是否有效
        """
        start_time = window.get("start_time")
        peak_time = window.get("peak_time")
        end_time = window.get("end_time")

        if start_time is None:
            return False

        # 峰值时间可选（有些危机可能没有明显峰值）
        if peak_time is not None and start_time is not None:
            if peak_time < start_time:
                return False

        if end_time is not None and start_time is not None:
            if end_time < start_time:
                return False

        return True

    def _calculate_baseline(
        self,
        values: List[float],
        timestamps: List[datetime]
    ) -> Optional[float]:
        """计算基线值（使用前半段均值）"""
        if not values or len(values) < 10:
            return None

        # 使用前1/3或前baseline_window_seconds计算均值
        half_idx = max(1, len(values) // 3)
        baseline_values = values[:half_idx]

        if not baseline_values:
            return None

        return float(np.mean(baseline_values))

    def _check_stability(
        self,
        values: List[float],
        timestamps: List[datetime],
        current_idx: int,
        total_len: int
    ) -> bool:
        """
        检查当前点是否处于稳态
        """
        if current_idx < 3:
            return False

        # 使用最近几个点判断稳态
        window_size = min(5, total_len - current_idx)
        if window_size < 3:
            return False

        recent_values = values[current_idx:current_idx + window_size]
        if len(recent_values) < 3:
            return False

        # 稳态标准：变异系数 < 0.02
        mean_val = np.mean(recent_values)
        std_val = np.std(recent_values)

        if mean_val == 0:
            return False

        cv = std_val / mean_val
        return cv < 0.02

    def _build_crisis_window(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_start_time: datetime,
        crisis_end_idx: int,
        crisis_end_time: datetime
    ) -> Optional[Dict[str, Any]]:
        """构建危机窗口信息"""
        peak_time, peak_idx = self.detect_peak_time(
            ts, crisis_start_idx, crisis_end_idx
        )

        # 计算严重程度
        severity = self._calculate_severity(
            ts, crisis_start_idx, crisis_end_idx
        )

        window = {
            "start_idx": crisis_start_idx,
            "start_time": crisis_start_time,
            "peak_idx": peak_idx,
            "peak_time": peak_time,
            "end_idx": crisis_end_idx,
            "end_time": crisis_end_time,
            "severity": severity,
            "spo2_nadir": min(ts.spo2[crisis_start_idx:crisis_end_idx + 1]) if ts.spo2 else None,
            "hr_max": max(ts.heart_rate[crisis_start_idx:crisis_end_idx + 1]) if ts.heart_rate else None
        }

        if self.validate_crisis_sequence(window):
            return window

        return None

    def _calculate_severity(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> CrisisSeverity:
        """计算危机严重程度"""
        if not ts.spo2:
            return CrisisSeverity.MODERATE

        # 计算 SpO2 最低点与基线差
        baseline_spo2 = self._calculate_baseline(ts.spo2, ts.spo2_timestamps)
        if baseline_spo2 is None:
            baseline_spo2 = 98

        crisis_spo2 = ts.spo2[crisis_start_idx:crisis_end_idx + 1]
        if not crisis_spo2:
            return CrisisSeverity.MODERATE

        min_spo2 = min(crisis_spo2)
        spo2_drop = baseline_spo2 - min_spo2

        if spo2_drop >= 15:
            return CrisisSeverity.CRITICAL
        elif spo2_drop >= 10:
            return CrisisSeverity.SEVERE
        elif spo2_drop >= 5:
            return CrisisSeverity.MODERATE
        else:
            return CrisisSeverity.MILD


def detect_crisis_windows(ts: VitalSignTimeSeries) -> List[Dict[str, Any]]:
    """快捷函数：检测危机窗口"""
    detector = CrisisWindowDetector()
    return detector.detect_crisis_windows(ts)


def validate_crisis_sequence(window: Dict[str, Any]) -> bool:
    """快捷函数：验证危机序列"""
    detector = CrisisWindowDetector()
    return detector.validate_crisis_sequence(window)