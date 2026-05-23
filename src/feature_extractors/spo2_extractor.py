"""
Spo2特征提取器：从危机窗口提取Spo2相关特征
"""
import numpy as np
from datetime import datetime
from typing import List, Optional, Dict, Any
from ..models import VitalSignTimeSeries


class Spo2FeatureExtractor:
    """Spo2特征提取器"""

    def __init__(self, spo2_critical_threshold: float = 90.0, spo2_warning_threshold: float = 94.0):
        """
        初始化提取器

        Args:
            spo2_critical_threshold: Spo2危急值阈值
            spo2_warning_threshold: Spo2警告阈值
        """
        self.spo2_critical_threshold = spo2_critical_threshold
        self.spo2_warning_threshold = spo2_warning_threshold

    def extract_drop_depth(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算Spo2最低点与基线差值（下降深度）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            下降深度（基线 - 最低值），None 如果无法计算
        """
        if not ts.spo2 or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线Spo2（危机前稳态均值）
        baseline_spo2 = self._calculate_baseline(
            ts.spo2[:crisis_start_idx] if crisis_start_idx > 0 else ts.spo2[:10]
        )
        if baseline_spo2 is None:
            baseline_spo2 = np.mean(ts.spo2[:10])

        # 找危机期间的Spo2最低值
        spo2_slice = ts.spo2[crisis_start_idx:crisis_end_idx + 1]
        if not spo2_slice:
            return None

        min_spo2 = min(spo2_slice)

        # 下降深度 = 基线 - 最低值
        drop_depth = baseline_spo2 - min_spo2

        return float(drop_depth)

    def extract_recovery_curve_shape(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[Dict[str, Any]]:
        """
        计算恢复曲线形态（上升斜率、是否平滑）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            包含上升斜率和平滑度指标的字典，None 如果无法计算
        """
        if not ts.spo2 or crisis_end_idx <= crisis_start_idx:
            return None

        # 找危机期间Spo2最低点
        spo2_slice = ts.spo2[crisis_start_idx:crisis_end_idx + 1]
        if not spo2_slice or len(spo2_slice) < 5:
            return None

        min_idx = np.argmin(np.array(spo2_slice))
        min_spo2 = spo2_slice[min_idx]
        min_local_idx = crisis_start_idx + min_idx

        if min_local_idx >= len(ts.spo2) - 1:
            return None

        # 从最低点后计算恢复曲线
        recovery_spo2 = ts.spo2[min_local_idx:crisis_end_idx + 1]
        if len(recovery_spo2) < 3:
            return None

        # 计算上升斜率（线性回归斜率）
        x = np.arange(len(recovery_spo2))
        y = np.array(recovery_spo2)

        # 斜率 = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - (sum(x))^2)
        n = len(x)
        if n < 2:
            return None

        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xy = np.sum(x * y)
        sum_x2 = np.sum(x ** 2)

        denominator = n * sum_x2 - sum_x ** 2
        if denominator == 0:
            return None

        slope = (n * sum_xy - sum_x * sum_y) / denominator

        # 计算平滑度（恢复曲线的二阶差分标准差，越小越平滑）
        if len(recovery_spo2) >= 3:
            first_diff = np.diff(recovery_spo2)
            second_diff = np.diff(first_diff)
            smoothness = float(np.std(second_diff))
        else:
            smoothness = 0.0

        return {
            "slope": slope,
            "smoothness": smoothness,
            "min_spo2": min_spo2
        }

    def extract_intervention_delay(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算从Spo2下降到首次干预的时间（秒）

        这里用Spo2首次低于警告阈值的时间点作为干预信号时间

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            干预延迟时间（秒），None 如果无法计算
        """
        if not ts.spo2 or crisis_end_idx <= crisis_start_idx:
            return None

        # 找到Spo2首次低于警告阈值的时间点
        intervention_idx = None
        for i in range(crisis_start_idx, min(crisis_end_idx + 1, len(ts.spo2))):
            if ts.spo2[i] < self.spo2_warning_threshold:
                intervention_idx = i
                break

        if intervention_idx is None:
            # 如果没有低于警告阈值，用危机结束时间
            intervention_idx = crisis_end_idx

        # 计算从危机开始到干预的时间
        if (intervention_idx < len(ts.spo2_timestamps) and
            crisis_start_idx < len(ts.spo2_timestamps)):
            delay = (ts.spo2_timestamps[intervention_idx] -
                     ts.spo2_timestamps[crisis_start_idx]).total_seconds()
            return float(delay)

        return None

    def extract_reoxygenation_rate(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Optional[float]:
        """
        计算复氧速率（最低点恢复到基线的平均速率，单位：%/秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            复氧速率（%/秒），None 如果无法计算
        """
        if not ts.spo2 or crisis_end_idx <= crisis_start_idx:
            return None

        # 计算基线Spo2
        baseline_spo2 = self._calculate_baseline(
            ts.spo2[:crisis_start_idx] if crisis_start_idx > 0 else ts.spo2[:10]
        )
        if baseline_spo2 is None:
            baseline_spo2 = np.mean(ts.spo2[:10])

        # 找危机期间Spo2最低值
        spo2_slice = ts.spo2[crisis_start_idx:crisis_end_idx + 1]
        if not spo2_slice:
            return None

        min_idx = np.argmin(np.array(spo2_slice))
        min_spo2 = spo2_slice[min_idx]
        min_local_idx = crisis_start_idx + min_idx

        if min_local_idx >= len(ts.spo2) - 1:
            return None

        # 从最低点寻找恢复到基线的时间
        target_spo2 = baseline_spo2 * 0.99  # 恢复到基线的99%

        recovery_end_idx = None
        for i in range(min_local_idx + 1, len(ts.spo2)):
            if ts.spo2[i] >= target_spo2:
                recovery_end_idx = i
                break

        if recovery_end_idx is None:
            recovery_end_idx = len(ts.spo2) - 1

        # 计算时间差和Spo2差
        if (recovery_end_idx < len(ts.spo2_timestamps) and
            min_local_idx < len(ts.spo2_timestamps)):
            time_diff = (ts.spo2_timestamps[recovery_end_idx] -
                         ts.spo2_timestamps[min_local_idx]).total_seconds()

            if time_diff > 0:
                spo2_diff = ts.spo2[recovery_end_idx] - min_spo2
                rate = spo2_diff / time_diff  # %/秒
                return float(rate)

        return None

    def extract_all_features(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        crisis_end_idx: int
    ) -> Dict[str, Any]:
        """
        提取所有Spo2特征

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            crisis_end_idx: 危机结束索引

        Returns:
            特征字典
        """
        recovery_shape = self.extract_recovery_curve_shape(ts, crisis_start_idx, crisis_end_idx)

        return {
            "spo2_drop_depth": self.extract_drop_depth(ts, crisis_start_idx, crisis_end_idx),
            "spo2_recovery_slope": recovery_shape["slope"] if recovery_shape else None,
            "spo2_recovery_smoothness": recovery_shape["smoothness"] if recovery_shape else None,
            "spo2_intervention_delay": self.extract_intervention_delay(ts, crisis_start_idx, crisis_end_idx),
            "spo2_reoxygenation_rate": self.extract_reoxygenation_rate(ts, crisis_start_idx, crisis_end_idx)
        }

    def _calculate_baseline(self, values: List[float]) -> Optional[float]:
        """计算基线值（均值）"""
        if not values or len(values) < 3:
            return None
        return float(np.mean(values))


def extract_spo2_features(
    ts: VitalSignTimeSeries,
    crisis_start_idx: int,
    crisis_end_idx: int
) -> Dict[str, Any]:
    """快捷函数：提取Spo2特征"""
    extractor = Spo2FeatureExtractor()
    return extractor.extract_all_features(ts, crisis_start_idx, crisis_end_idx)