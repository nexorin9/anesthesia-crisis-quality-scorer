"""
心率特征提取器：从危机窗口提取心率相关特征
"""
import numpy as np
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any
from ..models import VitalSignTimeSeries, CrisisEvent


class HRFeatureExtractor:
    """心率特征提取器"""

    def __init__(self, stabilization_cv_threshold: float = 0.02):
        """
        初始化提取器

        Args:
            stabilization_cv_threshold: 稳态判定变异系数阈值
        """
        self.stabilization_cv_threshold = stabilization_cv_threshold

    def extract_recovery_speed(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算心率从峰值恢复到基线的时间（秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            恢复时间（秒），None 如果无法计算
        """
        if not ts.heart_rate or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线心率（危机前稳态均值）
        baseline_hr = self._calculate_baseline(
            ts.heart_rate[:crisis_start_idx] if crisis_start_idx > 0 else ts.heart_rate[:10]
        )
        if baseline_hr is None:
            baseline_hr = np.mean(ts.heart_rate[:10])

        # 找危机期间的心率峰值
        hr_slice = ts.heart_rate[crisis_start_idx:crisis_end_idx + 1]
        if not hr_slice:
            return None

        peak_idx = np.argmax(np.array(hr_slice))
        peak_hr = hr_slice[peak_idx]
        peak_local_idx = crisis_start_idx + peak_idx

        # 从峰值后寻找恢复到基线的时间
        if peak_local_idx >= len(ts.heart_rate) - 1:
            return None

        # 计算恢复到基线的时间（恢复到基线+10%范围内）
        target_hr = baseline_hr * 1.1  # 基线的110%作为恢复目标

        for i in range(peak_local_idx + 1, len(ts.heart_rate)):
            if ts.heart_rate[i] <= target_hr:
                # 计算时间差
                if (i < len(ts.heart_rate_timestamps) and
                    peak_local_idx < len(ts.heart_rate_timestamps)):
                    time_diff = (ts.heart_rate_timestamps[i] -
                                 ts.heart_rate_timestamps[peak_local_idx]).total_seconds()
                    return time_diff

        # 如果没有完全恢复，使用整个时间跨度
        if (crisis_end_idx < len(ts.heart_rate_timestamps) and
            crisis_start_idx < len(ts.heart_rate_timestamps)):
            time_diff = (ts.heart_rate_timestamps[crisis_end_idx] -
                         ts.heart_rate_timestamps[crisis_start_idx]).total_seconds()
            return time_diff

        return None

    def extract_overshoot_ratio(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算心率超调量（峰值/基线比例）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            超调比例（峰值/基线），None 如果无法计算
        """
        if not ts.heart_rate or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线心率
        baseline_hr = self._calculate_baseline(
            ts.heart_rate[:crisis_start_idx] if crisis_start_idx > 0 else ts.heart_rate[:10]
        )
        if baseline_hr is None:
            baseline_hr = np.mean(ts.heart_rate[:10])

        if baseline_hr == 0:
            return None

        # 找危机期间的心率峰值
        hr_slice = ts.heart_rate[crisis_start_idx:crisis_end_idx + 1]
        if not hr_slice:
            return None

        peak_hr = max(hr_slice)

        # 超调比例 = 峰值 / 基线
        overshoot_ratio = peak_hr / baseline_hr

        return overshoot_ratio

    def extract_oscillation_count(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[int]:
        """
        计算恢复曲线振荡次数（穿零次数）

        通过检测心率围绕基线振荡的次数来计算
        一次振荡 = 一次上穿基线 + 一次下穿基线

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            振荡次数，None 如果无法计算
        """
        if not ts.heart_rate or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线心率
        baseline_hr = self._calculate_baseline(
            ts.heart_rate[:crisis_start_idx] if crisis_start_idx > 0 else ts.heart_rate[:10]
        )
        if baseline_hr is None:
            baseline_hr = np.mean(ts.heart_rate[:10])

        # 获取恢复期心率数据（从危机结束往前推一段）
        recovery_start = max(crisis_start_idx, crisis_end_idx - 60)  # 取最后60个点
        recovery_hr = ts.heart_rate[recovery_start:crisis_end_idx + 1]

        if len(recovery_hr) < 5:
            return None

        # 转换为围绕基线的偏离信号
        deviations = np.array(recovery_hr) - baseline_hr

        # 统计穿零次数
        sign_changes = np.diff(np.sign(deviations))
        zero_crossings = np.where(sign_changes != 0)[0]

        # 振荡次数 = 穿零次数 / 2（一次完整振荡有两次穿零）
        oscillation_count = len(zero_crossings) // 2

        return oscillation_count

    def extract_stabilization_time(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算心率稳定时间（秒）

        稳定定义：连续N个点的变异系数 < 阈值

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            稳定时间（秒），None 如果无法计算
        """
        if not ts.heart_rate or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线心率
        baseline_hr = self._calculate_baseline(
            ts.heart_rate[:crisis_start_idx] if crisis_start_idx > 0 else ts.heart_rate[:10]
        )
        if baseline_hr is None:
            baseline_hr = np.mean(ts.heart_rate[:10])

        # 从危机后寻找稳定点
        search_start = crisis_end_idx
        window_size = 5  # 稳态判定窗口

        for i in range(search_start, min(len(ts.heart_rate) - window_size, search_start + 100)):
            # 检查最近window_size个点是否稳定
            recent_hr = ts.heart_rate[i:i + window_size]
            if len(recent_hr) < window_size:
                break

            mean_hr = np.mean(recent_hr)
            std_hr = np.std(recent_hr)

            if mean_hr == 0:
                continue

            cv = std_hr / mean_hr
            if cv < self.stabilization_cv_threshold:
                # 找到稳定点，计算从危机开始到稳定的时间
                if i < len(ts.heart_rate_timestamps) and crisis_start_idx < len(ts.heart_rate_timestamps):
                    stabilization_time = (ts.heart_rate_timestamps[i] -
                                         ts.heart_rate_timestamps[crisis_start_idx]).total_seconds()
                    return stabilization_time

        # 如果没找到明确稳定点，返回整个危机窗口时长
        if (crisis_end_idx < len(ts.heart_rate_timestamps) and
            crisis_start_idx < len(ts.heart_rate_timestamps)):
            total_time = (ts.heart_rate_timestamps[crisis_end_idx] -
                          ts.heart_rate_timestamps[crisis_start_idx]).total_seconds()
            return total_time

        return None

    def extract_all_features(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Dict[str, Any]:
        """
        提取所有心率特征

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            特征字典
        """
        return {
            "hr_recovery_speed": self.extract_recovery_speed(ts, crisis_start_idx, crisis_end_idx),
            "hr_overshoot_ratio": self.extract_overshoot_ratio(ts, crisis_start_idx, crisis_end_idx),
            "hr_oscillation_count": self.extract_oscillation_count(ts, crisis_start_idx, crisis_end_idx),
            "hr_stabilization_time": self.extract_stabilization_time(ts, crisis_start_idx, crisis_end_idx)
        }

    def _calculate_baseline(self, values: List[float]) -> Optional[float]:
        """计算基线值（均值）"""
        if not values or len(values) < 3:
            return None
        return float(np.mean(values))


def extract_hr_features(
    ts: VitalSignTimeSeries,
    crisis_start_idx: int,
    crisis_end_idx: int
) -> Dict[str, Any]:
    """快捷函数：提取心率特征"""
    extractor = HRFeatureExtractor()
    return extractor.extract_all_features(ts, crisis_start_idx, crisis_end_idx)