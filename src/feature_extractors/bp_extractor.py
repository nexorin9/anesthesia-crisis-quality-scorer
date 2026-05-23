"""
血压特征提取器：从危机窗口提取血压相关特征
"""
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any
from ..models import VitalSignTimeSeries


class BPFeatureExtractor:
    """血压特征提取器"""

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
        计算血压从峰值恢复到基线的时间（秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            恢复时间（秒），None 如果无法计算
        """
        if not ts.blood_pressure_sys or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线收缩压（危机前稳态均值）
        baseline_bp = self._calculate_baseline(
            ts.blood_pressure_sys[:crisis_start_idx] if crisis_start_idx > 0 else ts.blood_pressure_sys[:10]
        )
        if baseline_bp is None:
            baseline_bp = np.mean(ts.blood_pressure_sys[:10])

        # 找危机期间的血压峰值
        bp_slice = ts.blood_pressure_sys[crisis_start_idx:crisis_end_idx + 1]
        if not bp_slice:
            return None

        peak_idx = np.argmax(np.array(bp_slice))
        peak_bp = bp_slice[peak_idx]
        peak_local_idx = crisis_start_idx + peak_idx

        if peak_local_idx >= len(ts.blood_pressure_sys) - 1:
            return None

        # 计算恢复到基线的时间（恢复到基线+10%范围内）
        target_bp = baseline_bp * 1.1

        for i in range(peak_local_idx + 1, len(ts.blood_pressure_sys)):
            if ts.blood_pressure_sys[i] <= target_bp:
                if i < len(ts.bp_timestamps) and peak_local_idx < len(ts.bp_timestamps):
                    time_diff = (ts.bp_timestamps[i] -
                                 ts.bp_timestamps[peak_local_idx]).total_seconds()
                    return time_diff

        # 如果没有完全恢复，使用整个时间跨度
        if (crisis_end_idx < len(ts.bp_timestamps) and
            crisis_start_idx < len(ts.bp_timestamps)):
            time_diff = (ts.bp_timestamps[crisis_end_idx] -
                         ts.bp_timestamps[crisis_start_idx]).total_seconds()
            return time_diff

        return None

    def extract_overshoot_ratio(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算血压超调量（峰值/基线比例）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            超调比例（峰值/基线），None 如果无法计算
        """
        if not ts.blood_pressure_sys or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线血压
        baseline_bp = self._calculate_baseline(
            ts.blood_pressure_sys[:crisis_start_idx] if crisis_start_idx > 0 else ts.blood_pressure_sys[:10]
        )
        if baseline_bp is None:
            baseline_bp = np.mean(ts.blood_pressure_sys[:10])

        if baseline_bp == 0:
            return None

        # 找危机期间的血压峰值
        bp_slice = ts.blood_pressure_sys[crisis_start_idx:crisis_end_idx + 1]
        if not bp_slice:
            return None

        peak_bp = max(bp_slice)

        # 超调比例 = 峰值 / 基线
        overshoot_ratio = peak_bp / baseline_bp

        return overshoot_ratio

    def extract_oscillation_count(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[int]:
        """
        计算血压恢复曲线振荡次数（穿零次数）

        通过检测血压围绕基线振荡的次数来计算
        一次振荡 = 一次上穿基线 + 一次下穿基线

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            振荡次数，None 如果无法计算
        """
        if not ts.blood_pressure_sys or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线血压
        baseline_bp = self._calculate_baseline(
            ts.blood_pressure_sys[:crisis_start_idx] if crisis_start_idx > 0 else ts.blood_pressure_sys[:10]
        )
        if baseline_bp is None:
            baseline_bp = np.mean(ts.blood_pressure_sys[:10])

        # 获取恢复期血压数据（从危机结束往前推一段）
        recovery_start = max(crisis_start_idx, crisis_end_idx - 60)
        recovery_bp = ts.blood_pressure_sys[recovery_start:crisis_end_idx + 1]

        if len(recovery_bp) < 5:
            return None

        # 转换为围绕基线的偏离信号
        deviations = np.array(recovery_bp) - baseline_bp

        # 统计穿零次数
        sign_changes = np.diff(np.sign(deviations))
        zero_crossings = np.where(sign_changes != 0)[0]

        # 振荡次数 = 穿零次数 / 2
        oscillation_count = len(zero_crossings) // 2

        return oscillation_count

    def extract_mean_arterial_pressure_recovery(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算平均动脉压（MAP）恢复时间

        MAP = (收缩压 + 2 * 舒张压) / 3

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            MAP恢复时间（秒），None 如果无法计算
        """
        if (not ts.blood_pressure_sys or not ts.blood_pressure_dia or
            crisis_end_idx <= crisis_start_idx):
            return None

        # 计算基线MAP
        baseline_map = self._calculate_baseline_map(
            ts.blood_pressure_sys[:crisis_start_idx] if crisis_start_idx > 0 else ts.blood_pressure_sys[:10],
            ts.blood_pressure_dia[:crisis_start_idx] if crisis_start_idx > 0 else ts.blood_pressure_dia[:10]
        )
        if baseline_map is None:
            baseline_map = self._calculate_baseline_map(
                ts.blood_pressure_sys[:10],
                ts.blood_pressure_dia[:10]
            )

        if baseline_map is None or baseline_map == 0:
            return None

        # 计算危机期间MAP序列
        map_slice = self._compute_map_series(
            ts.blood_pressure_sys[crisis_start_idx:crisis_end_idx + 1],
            ts.blood_pressure_dia[crisis_start_idx:crisis_end_idx + 1]
        )
        if not map_slice:
            return None

        # 找MAP峰值
        peak_map = max(map_slice)
        peak_local_idx = np.argmax(np.array(map_slice))

        # 从峰值后寻找恢复到基线的时间
        recovery_start_idx = crisis_start_idx + peak_local_idx + 1
        if recovery_start_idx >= len(ts.blood_pressure_sys):
            return None

        target_map = baseline_map * 1.1  # 基线的110%作为恢复目标

        for i in range(recovery_start_idx, len(ts.blood_pressure_sys)):
            current_map = (ts.blood_pressure_sys[i] + 2 * ts.blood_pressure_dia[i]) / 3
            if current_map <= target_map:
                if i < len(ts.bp_timestamps) and recovery_start_idx < len(ts.bp_timestamps):
                    time_diff = (ts.bp_timestamps[i] -
                                 ts.bp_timestamps[recovery_start_idx]).total_seconds()
                    return time_diff

        # 如果没有完全恢复，使用整个时间跨度
        if (crisis_end_idx < len(ts.bp_timestamps) and
            crisis_start_idx < len(ts.bp_timestamps)):
            time_diff = (ts.bp_timestamps[crisis_end_idx] -
                         ts.bp_timestamps[crisis_start_idx]).total_seconds()
            return time_diff

        return None

    def extract_all_features(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Dict[str, Any]:
        """
        提取所有血压特征

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            特征字典
        """
        return {
            "bp_recovery_speed": self.extract_recovery_speed(ts, crisis_start_idx, crisis_end_idx),
            "bp_overshoot_ratio": self.extract_overshoot_ratio(ts, crisis_start_idx, crisis_end_idx),
            "bp_oscillation_count": self.extract_oscillation_count(ts, crisis_start_idx, crisis_end_idx),
            "map_recovery_time": self.extract_mean_arterial_pressure_recovery(ts, crisis_start_idx, crisis_end_idx)
        }

    def _calculate_baseline(self, values: List[float]) -> Optional[float]:
        """计算基线值（均值）"""
        if not values or len(values) < 3:
            return None
        return float(np.mean(values))

    def _calculate_baseline_map(
        self,
        sys_values: List[float],
        dia_values: List[float]
    ) -> Optional[float]:
        """计算基线MAP"""
        if not sys_values or not dia_values or len(sys_values) != len(dia_values):
            return None

        map_values = [(sys_values[i] + 2 * dia_values[i]) / 3 for i in range(len(sys_values))]
        return self._calculate_baseline(map_values)

    def _compute_map_series(
        self,
        sys_values: List[float],
        dia_values: List[float]
    ) -> List[float]:
        """计算MAP序列"""
        if not sys_values or not dia_values or len(sys_values) != len(dia_values):
            return []
        return [(sys_values[i] + 2 * dia_values[i]) / 3 for i in range(len(sys_values))]


def extract_bp_features(
    ts: VitalSignTimeSeries,
    crisis_start_idx: int,
    crisis_end_idx: int
) -> Dict[str, Any]:
    """快捷函数：提取血压特征"""
    extractor = BPFeatureExtractor()
    return extractor.extract_all_features(ts, crisis_start_idx, crisis_end_idx)