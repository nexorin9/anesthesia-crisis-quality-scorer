"""
数据模型定义：VitalSign、VitalSignTimeSeries、CrisisEvent、DoctorProfile
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any


class VitalSignType(Enum):
    """生命体征类型枚举"""
    HEART_RATE = "heart_rate"
    BLOOD_PRESSURE_SYS = "blood_pressure_sys"
    BLOOD_PRESSURE_DIA = "blood_pressure_dia"
    SPO2 = "spo2"
    TEMPERATURE = "temperature"
    RESPONSE_RATE = "response_rate"


class CrisisSeverity(Enum):
    """危机严重程度"""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


@dataclass
class VitalSign:
    """单点生命体征数据"""
    timestamp: datetime
    type: VitalSignType
    value: float
    unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "type": self.type.value,
            "value": self.value,
            "unit": self.unit
        }


@dataclass
class VitalSignTimeSeries:
    """生命体征时序数据"""
    patient_id: str
    session_id: str
    start_time: datetime
    end_time: datetime
    heart_rate: List[float] = field(default_factory=list)
    heart_rate_timestamps: List[datetime] = field(default_factory=list)
    blood_pressure_sys: List[float] = field(default_factory=list)
    blood_pressure_dia: List[float] = field(default_factory=list)
    bp_timestamps: List[datetime] = field(default_factory=list)
    spo2: List[float] = field(default_factory=list)
    spo2_timestamps: List[datetime] = field(default_factory=list)

    def add_heart_rate(self, timestamp: datetime, value: float):
        self.heart_rate.append(value)
        self.heart_rate_timestamps.append(timestamp)

    def add_blood_pressure(self, timestamp: datetime, sys_value: float, dia_value: float):
        self.blood_pressure_sys.append(sys_value)
        self.blood_pressure_dia.append(dia_value)
        self.bp_timestamps.append(timestamp)

    def add_spo2(self, timestamp: datetime, value: float):
        self.spo2.append(value)
        self.spo2_timestamps.append(timestamp)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "heart_rate": self.heart_rate,
            "heart_rate_timestamps": [t.isoformat() for t in self.heart_rate_timestamps],
            "blood_pressure_sys": self.blood_pressure_sys,
            "blood_pressure_dia": self.blood_pressure_dia,
            "bp_timestamps": [t.isoformat() for t in self.bp_timestamps],
            "spo2": self.spo2,
            "spo2_timestamps": [t.isoformat() for t in self.spo2_timestamps]
        }


@dataclass
class CrisisEvent:
    """危机事件"""
    session_id: str
    crisis_id: str
    start_time: datetime
    peak_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    severity: CrisisSeverity = CrisisSeverity.MODERATE

    # 干预相关信息
    first_response_time: Optional[float] = None  # 秒
    drug_admin_delay: Optional[float] = None
    ventilation_start_delay: Optional[float] = None
    intervention_sequence: List[str] = field(default_factory=list)

    # 特征
    hr_recovery_speed: Optional[float] = None
    hr_overshoot_ratio: Optional[float] = None
    hr_oscillation_count: Optional[int] = None
    hr_stabilization_time: Optional[float] = None

    bp_recovery_speed: Optional[float] = None
    bp_overshoot_ratio: Optional[float] = None
    bp_oscillation_count: Optional[int] = None
    map_recovery_time: Optional[float] = None

    spo2_drop_depth: Optional[float] = None
    spo2_recovery_curve_shape: Optional[float] = None
    spo2_intervention_delay: Optional[float] = None
    reoxygenation_rate: Optional[float] = None

    # 聚类结果
    quality_label: Optional[str] = None  # "excellent", "good", "poor"
    cluster_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "crisis_id": self.crisis_id,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "peak_time": self.peak_time.isoformat() if self.peak_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "severity": self.severity.value,
            "first_response_time": self.first_response_time,
            "drug_admin_delay": self.drug_admin_delay,
            "ventilation_start_delay": self.ventilation_start_delay,
            "intervention_sequence": self.intervention_sequence,
            "hr_recovery_speed": self.hr_recovery_speed,
            "hr_overshoot_ratio": self.hr_overshoot_ratio,
            "hr_oscillation_count": self.hr_oscillation_count,
            "hr_stabilization_time": self.hr_stabilization_time,
            "bp_recovery_speed": self.bp_recovery_speed,
            "bp_overshoot_ratio": self.bp_overshoot_ratio,
            "bp_oscillation_count": self.bp_oscillation_count,
            "map_recovery_time": self.map_recovery_time,
            "spo2_drop_depth": self.spo2_drop_depth,
            "spo2_recovery_curve_shape": self.spo2_recovery_curve_shape,
            "spo2_intervention_delay": self.spo2_intervention_delay,
            "reoxygenation_rate": self.reoxygenation_rate,
            "quality_label": self.quality_label,
            "cluster_id": self.cluster_id
        }


@dataclass
class DoctorProfile:
    """医生档案"""
    doctor_id: str
    name: str
    department: str

    # 风格参数（用于模拟不同医生的处置风格）
    response_speed_mean: float = 30.0  # 平均响应时间（秒）
    response_speed_std: float = 10.0
    intervention_aggressiveness: float = 0.5  # 干预激进程度 0-1

    # 历史基线
    baseline_hr_recovery: Optional[float] = None
    baseline_bp_recovery: Optional[float] = None
    baseline_spo2_recovery: Optional[float] = None

    # 标签
    style_label: Optional[str] = None  # "fast_responder", "cautious", "aggressive"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doctor_id": self.doctor_id,
            "name": self.name,
            "department": self.department,
            "response_speed_mean": self.response_speed_mean,
            "response_speed_std": self.response_speed_std,
            "intervention_aggressiveness": self.intervention_aggressiveness,
            "baseline_hr_recovery": self.baseline_hr_recovery,
            "baseline_bp_recovery": self.baseline_bp_recovery,
            "baseline_spo2_recovery": self.baseline_spo2_recovery,
            "style_label": self.style_label
        }