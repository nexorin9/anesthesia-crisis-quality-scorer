"""
特征向量构建器：将所有提取的特征整合为统一特征向量，供聚类引擎使用
"""
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from .models import VitalSignTimeSeries, CrisisEvent, DoctorProfile


class FeatureVectorBuilder:
    """特征向量构建器"""

    # 特征名称列表（用于构建向量）
    FEATURE_NAMES = [
        # 心率特征
        "hr_recovery_speed",
        "hr_overshoot_ratio",
        "hr_oscillation_count",
        "hr_stabilization_time",
        # 血压特征
        "bp_recovery_speed",
        "bp_overshoot_ratio",
        "bp_oscillation_count",
        "map_recovery_time",
        # Spo2特征
        "spo2_drop_depth",
        "spo2_recovery_slope",
        "spo2_recovery_smoothness",
        "spo2_intervention_delay",
        "spo2_reoxygenation_rate",
        # 干预特征
        "first_response_time",
        "drug_admin_delay",
        "ventilation_start_delay",
        "intervention_sequence_score",
        "intervention_is_standard",
        "intervention_count"
    ]

    def __init__(self, missing_value_placeholder: float = -999.0):
        """
        初始化构建器

        Args:
            missing_value_placeholder: 缺失值填充标记
        """
        self.missing_value_placeholder = missing_value_placeholder

    def build_feature_vector(
        self,
        hr_features: Dict[str, Any],
        bp_features: Dict[str, Any],
        spo2_features: Dict[str, Any],
        intervention_features: Dict[str, Any]
    ) -> np.ndarray:
        """
        整合所有特征为统一特征向量

        Args:
            hr_features: 心率特征字典
            bp_features: 血压特征字典
            spo2_features: Spo2特征字典
            intervention_features: 干预特征字典

        Returns:
            特征向量 numpy array
        """
        feature_vector = []

        for feature_name in self.FEATURE_NAMES:
            if feature_name in hr_features:
                value = hr_features[feature_name]
            elif feature_name in bp_features:
                value = bp_features[feature_name]
            elif feature_name in spo2_features:
                value = spo2_features[feature_name]
            elif feature_name in intervention_features:
                value = intervention_features[feature_name]
            else:
                value = None

            if value is None or (isinstance(value, float) and np.isnan(value)):
                feature_vector.append(self.missing_value_placeholder)
            else:
                feature_vector.append(float(value))

        return np.array(feature_vector)

    def build_from_crisis_event(
        self,
        event: CrisisEvent
    ) -> np.ndarray:
        """
        从 CrisisEvent 直接构建特征向量

        Args:
            event: 危机事件

        Returns:
            特征向量 numpy array
        """
        hr_features = {
            "hr_recovery_speed": event.hr_recovery_speed,
            "hr_overshoot_ratio": event.hr_overshoot_ratio,
            "hr_oscillation_count": event.hr_oscillation_count,
            "hr_stabilization_time": event.hr_stabilization_time,
        }
        bp_features = {
            "bp_recovery_speed": event.bp_recovery_speed,
            "bp_overshoot_ratio": event.bp_overshoot_ratio,
            "bp_oscillation_count": event.bp_oscillation_count,
            "map_recovery_time": event.map_recovery_time,
        }
        spo2_features = {
            "spo2_drop_depth": event.spo2_drop_depth,
            "spo2_recovery_curve_shape": event.spo2_recovery_curve_shape,
            "spo2_intervention_delay": event.spo2_intervention_delay,
            "reoxygenation_rate": event.reoxygenation_rate,
        }
        # 干预特征需要从事件中提取（如果有）
        intervention_features = {
            "first_response_time": event.first_response_time,
            "drug_admin_delay": event.drug_admin_delay,
            "ventilation_start_delay": event.ventilation_start_delay,
        }

        return self.build_feature_vector(hr_features, bp_features, spo2_features, intervention_features)

    def normalize_by_doctor_baseline(
        self,
        feature_vector: np.ndarray,
        doctor_profile: Optional[DoctorProfile] = None,
        baseline_stats: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> np.ndarray:
        """
        用医生个人历史基线 z-score 标准化（消除个体差异）

        Args:
            feature_vector: 原始特征向量
            doctor_profile: 医生档案（包含历史基线）
            baseline_stats: 基线统计量 dict {特征名: (均值, 标准差)}

        Returns:
            标准化后的特征向量
        """
        normalized_vector = feature_vector.copy().astype(float)

        # 将缺失值填充为 NaN 以便后续处理
        normalized_vector = np.where(
            normalized_vector == self.missing_value_placeholder,
            np.nan,
            normalized_vector
        )

        # 如果有医生档案，使用档案中的基线
        if doctor_profile is not None:
            baseline_map = {
                "hr_recovery_speed": doctor_profile.baseline_hr_recovery,
                "bp_recovery_speed": doctor_profile.baseline_bp_recovery,
                "spo2_intervention_delay": doctor_profile.baseline_spo2_recovery,
            }

            for i, feature_name in enumerate(self.FEATURE_NAMES):
                if np.isnan(normalized_vector[i]):
                    continue

                baseline_value = baseline_map.get(feature_name)
                if baseline_value is not None and baseline_value > 0:
                    # 使用医生历史基线标准化
                    # 对于时间类特征，使用相对比率
                    if "time" in feature_name or "delay" in feature_name or "speed" in feature_name:
                        normalized_vector[i] = normalized_vector[i] / baseline_value
                    else:
                        normalized_vector[i] = normalized_vector[i] / baseline_value

        # 如果有基线统计量，使用 z-score 标准化
        elif baseline_stats is not None:
            for i, feature_name in enumerate(self.FEATURE_NAMES):
                if np.isnan(normalized_vector[i]):
                    continue

                if feature_name in baseline_stats:
                    mean_val, std_val = baseline_stats[feature_name]
                    if std_val > 0:
                        normalized_vector[i] = (normalized_vector[i] - mean_val) / std_val

        # 将 NaN 还原为填充值
        normalized_vector = np.where(
            np.isnan(normalized_vector),
            self.missing_value_placeholder,
            normalized_vector
        )

        return normalized_vector

    def handle_missing_features(
        self,
        feature_vector: np.ndarray,
        strategy: str = "mean"
    ) -> np.ndarray:
        """
        处理特征缺失情况

        Args:
            feature_vector: 原始特征向量
            strategy: 填充策略 ("mean", "median", "zero", "placeholder")

        Returns:
            处理后的特征向量
        """
        result_vector = feature_vector.copy().astype(float)

        # 识别缺失值索引
        missing_indices = np.where(result_vector == self.missing_value_placeholder)[0]

        if len(missing_indices) == 0:
            return result_vector

        if strategy == "zero":
            result_vector[missing_indices] = 0.0

        elif strategy == "mean":
            # 使用非缺失值的均值填充
            valid_values = result_vector[result_vector != self.missing_value_placeholder]
            if len(valid_values) > 0:
                fill_value = np.mean(valid_values)
            else:
                fill_value = 0.0
            result_vector[missing_indices] = fill_value

        elif strategy == "median":
            valid_values = result_vector[result_vector != self.missing_value_placeholder]
            if len(valid_values) > 0:
                fill_value = np.median(valid_values)
            else:
                fill_value = 0.0
            result_vector[missing_indices] = fill_value

        # "placeholder" 策略保持原值不变

        return result_vector

    def validate_feature_vector(
        self,
        feature_vector: np.ndarray
    ) -> Tuple[bool, List[str]]:
        """
        验证特征向量完整性

        Args:
            feature_vector: 特征向量

        Returns:
            (是否有效, 警告信息列表)
        """
        warnings = []
        is_valid = True

        # 检查向量长度
        if len(feature_vector) != len(self.FEATURE_NAMES):
            warnings.append(f"特征向量长度不匹配: 期望 {len(self.FEATURE_NAMES)}, 实际 {len(feature_vector)}")
            is_valid = False

        # 检查是否有过多缺失值
        missing_count = np.sum(feature_vector == self.missing_value_placeholder)
        missing_ratio = missing_count / len(feature_vector) if len(feature_vector) > 0 else 0

        if missing_ratio > 0.5:
            warnings.append(f"缺失值比例过高: {missing_ratio:.1%}")
            is_valid = False
        elif missing_ratio > 0.3:
            warnings.append(f"缺失值比例较高: {missing_ratio:.1%}")

        # 检查特征值范围（异常值检测）
        for i, (feature_name, value) in enumerate(zip(self.FEATURE_NAMES, feature_vector)):
            if value == self.missing_value_placeholder:
                continue

            # 检查负值（对于某些特征应该为正）
            if value < 0 and feature_name not in ["intervention_sequence_score"]:
                warnings.append(f"{feature_name} 出现负值: {value}")

            # 检查极端值（超过 3 个标准差）
            # 这里简化为检查某些已知的合理范围
            if feature_name == "hr_oscillation_count" or feature_name == "bp_oscillation_count":
                if value > 20:
                    warnings.append(f"{feature_name} 振荡次数异常高: {value}")
            elif "_ratio" in feature_name or "_slope" in feature_name:
                if abs(value) > 10:
                    warnings.append(f"{feature_name} 值异常: {value}")

        return is_valid, warnings

    def get_feature_names(self) -> List[str]:
        """获取特征名称列表"""
        return self.FEATURE_NAMES.copy()

    def vector_to_dict(
        self,
        feature_vector: np.ndarray,
        include_names: bool = True
    ) -> Dict[str, float]:
        """
        将特征向量转换为字典

        Args:
            feature_vector: 特征向量
            include_names: 是否包含特征名称

        Returns:
            特征字典
        """
        if include_names:
            return {
                name: float(value)
                for name, value in zip(self.FEATURE_NAMES, feature_vector)
            }
        else:
            return {f"f{i}": float(v) for i, v in enumerate(feature_vector)}


def build_feature_vector(
    hr_features: Dict[str, Any],
    bp_features: Dict[str, Any],
    spo2_features: Dict[str, Any],
    intervention_features: Dict[str, Any]
) -> np.ndarray:
    """快捷函数：构建特征向量"""
    builder = FeatureVectorBuilder()
    return builder.build_feature_vector(hr_features, bp_features, spo2_features, intervention_features)