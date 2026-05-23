"""
干预延迟特征提取器：从危机窗口提取医生干预相关特征
"""
import numpy as np
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from ..models import VitalSignTimeSeries, CrisisEvent


class InterventionType(Enum):
    """干预措施类型枚举"""
    DRUG_ADMIN = "drug_administration"
    VENTILATION = "ventilation"
    FLUID_RESUSCITATION = "fluid_resuscitation"
    POSITION_CHANGE = "position_change"
    EMERGENCY_CALL = "emergency_call"
    OTHER = "other"


class InterventionDelayExtractor:
    """干预延迟特征提取器"""

    def __init__(
        self,
        crisis_start_threshold: float = 90.0,
        warning_threshold: float = 94.0
    ):
        """
        初始化提取器

        Args:
            crisis_start_threshold: 危机起始Spo2阈值
            warning_threshold: 警告阈值
        """
        self.crisis_start_threshold = crisis_start_threshold
        self.warning_threshold = warning_threshold

    def extract_first_response_time(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        intervention_timestamps: List[datetime]
    ) -> Optional[float]:
        """
        计算从危机开始到首次干预的时间（秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            intervention_timestamps: 干预时间戳列表

        Returns:
            首次响应时间（秒），None 如果无法计算
        """
        if not intervention_timestamps:
            return None

        if crisis_start_idx >= len(ts.spo2_timestamps):
            return None

        crisis_start_time = ts.spo2_timestamps[crisis_start_idx]

        # 找到首次干预时间
        first_intervention = intervention_timestamps[0]
        delay = (first_intervention - crisis_start_time).total_seconds()

        return float(delay) if delay >= 0 else None

    def extract_drug_admin_delay(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        intervention_timestamps: List[datetime],
        intervention_types: List[str]
    ) -> Optional[float]:
        """
        计算给药延迟时间（秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            intervention_timestamps: 干预时间戳列表
            intervention_types: 干预措施类型列表（对应时间戳顺序）

        Returns:
            给药延迟时间（秒），None 如果无法计算
        """
        if not intervention_timestamps or crisis_start_idx >= len(ts.spo2_timestamps):
            return None

        crisis_start_time = ts.spo2_timestamps[crisis_start_idx]

        # 找到首次给药干预
        for i, int_type in enumerate(intervention_types):
            if "drug" in int_type.lower() or "medication" in int_type.lower():
                drug_time = intervention_timestamps[i]
                delay = (drug_time - crisis_start_time).total_seconds()
                return float(delay) if delay >= 0 else None

        return None

    def extract_ventilation_start_delay(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        intervention_timestamps: List[datetime],
        intervention_types: List[str]
    ) -> Optional[float]:
        """
        计算通气支持启动延迟（秒）

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            intervention_timestamps: 干预时间戳列表
            intervention_types: 干预措施类型列表

        Returns:
            通气启动延迟时间（秒），None 如果无法计算
        """
        if not intervention_timestamps or crisis_start_idx >= len(ts.spo2_timestamps):
            return None

        crisis_start_time = ts.spo2_timestamps[crisis_start_idx]

        # 找到首次通气干预
        for i, int_type in enumerate(intervention_types):
            if "ventil" in int_type.lower() or "airway" in int_type.lower():
                vent_time = intervention_timestamps[i]
                delay = (vent_time - crisis_start_time).total_seconds()
                return float(delay) if delay >= 0 else None

        return None

    def extract_intervention_sequence(
        self,
        intervention_types: List[str]
    ) -> Optional[Dict[str, Any]]:
        """
        分析干预措施顺序（是否规范）

        标准顺序：识别危机 -> 给药 -> 通气支持（根据临床指南简化）

        Args:
            intervention_types: 干预措施类型列表

        Returns:
            包含干预顺序评估结果的字典，None 如果无法计算
        """
        if not intervention_types or len(intervention_types) < 2:
            return None

        # 定义标准顺序（按优先级）
        standard_order = [
            "emergency_call",  # 呼叫求助
            "drug_administration",  # 给药
            "ventilation",  # 通气
            "fluid_resuscitation",  # 液体复苏
            "position_change"  # 体位改变
        ]

        # 提取实际顺序中存在的类型
        actual_order = []
        for int_type in intervention_types:
            normalized = int_type.lower()
            for std_type in standard_order:
                if std_type in normalized or normalized in std_type:
                    if std_type not in actual_order:
                        actual_order.append(std_type)
                    break

        if len(actual_order) < 2:
            return None

        # 计算顺序正确性得分
        correct_count = 0
        for i, act_type in enumerate(actual_order):
            if i == 0:
                # 首个干预应是呼叫或给药
                if act_type in ["emergency_call", "drug_administration"]:
                    correct_count += 1
            else:
                # 检查是否遵循标准顺序
                prev_pos = standard_order.index(actual_order[i - 1]) if actual_order[i - 1] in standard_order else -1
                curr_pos = standard_order.index(act_type) if act_type in standard_order else -1
                if curr_pos > prev_pos:
                    correct_count += 1

        sequence_score = correct_count / (len(actual_order) - 1) if len(actual_order) > 1 else 1.0

        # 判断是否符合规范
        is_standard = sequence_score >= 0.6

        return {
            "actual_order": actual_order,
            "sequence_score": sequence_score,
            "is_standard": is_standard,
            "deviation_count": len(actual_order) - correct_count - 1 if len(actual_order) > 1 else 0
        }

    def extract_intervention_count(
        self,
        intervention_types: List[str]
    ) -> int:
        """
        统计干预措施总次数

        Args:
            intervention_types: 干预措施类型列表

        Returns:
            干预措施总次数
        """
        return len(intervention_types) if intervention_types else 0

    def extract_all_features(
        self,
        ts: VitalSignTimeSeries,
        crisis_start_idx: int,
        intervention_timestamps: List[datetime],
        intervention_types: List[str]
    ) -> Dict[str, Any]:
        """
        提取所有干预延迟特征

        Args:
            ts: 生命体征时序数据
            crisis_start_idx: 危机开始索引
            intervention_timestamps: 干预时间戳列表
            intervention_types: 干预措施类型列表

        Returns:
            特征字典
        """
        sequence_info = self.extract_intervention_sequence(intervention_types)

        return {
            "first_response_time": self.extract_first_response_time(
                ts, crisis_start_idx, intervention_timestamps
            ),
            "drug_admin_delay": self.extract_drug_admin_delay(
                ts, crisis_start_idx, intervention_timestamps, intervention_types
            ),
            "ventilation_start_delay": self.extract_ventilation_start_delay(
                ts, crisis_start_idx, intervention_timestamps, intervention_types
            ),
            "intervention_sequence_score": sequence_info["sequence_score"] if sequence_info else None,
            "intervention_is_standard": sequence_info["is_standard"] if sequence_info else None,
            "intervention_count": self.extract_intervention_count(intervention_types)
        }


def extract_intervention_features(
    ts: VitalSignTimeSeries,
    crisis_start_idx: int,
    intervention_timestamps: List[datetime],
    intervention_types: List[str]
) -> Dict[str, Any]:
    """快捷函数：提取干预延迟特征"""
    extractor = InterventionDelayExtractor()
    return extractor.extract_all_features(
        ts, crisis_start_idx, intervention_timestamps, intervention_types
    )