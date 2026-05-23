"""
监护仪波形模拟器：生成正常/危机/恢复波形数据
"""
import random
import math
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
from .models import (
    VitalSignTimeSeries, VitalSignType, CrisisEvent,
    CrisisSeverity, DoctorProfile
)


class WaveformSimulator:
    """波形数据生成器"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            self.np_random = random.Random(seed)
        else:
            self.np_random = random.Random()

    def generate_normal_waveform(
        self,
        patient_id: str,
        session_id: str,
        duration_minutes: int = 30,
        start_time: Optional[datetime] = None
    ) -> VitalSignTimeSeries:
        """
        生成正常稳态波形
        """
        if start_time is None:
            start_time = datetime.now()

        ts = VitalSignTimeSeries(
            patient_id=patient_id,
            session_id=session_id,
            start_time=start_time,
            end_time=start_time + timedelta(minutes=duration_minutes)
        )

        # 正常基线值
        base_hr = random.randint(60, 90)
        base_sys = random.randint(110, 130)
        base_dia = random.randint(60, 80)
        base_spo2 = random.randint(96, 100)

        # 生成采样点（每5秒一个点）
        num_points = duration_minutes * 12

        for i in range(num_points):
            timestamp = start_time + timedelta(seconds=i * 5)

            # 心率：小幅波动 ±5
            hr = base_hr + random.uniform(-5, 5)
            ts.add_heart_rate(timestamp, hr)

            # 血压：小幅波动
            sys = base_sys + random.uniform(-5, 5)
            dia = base_dia + random.uniform(-3, 3)
            ts.add_blood_pressure(timestamp, sys, dia)

            # SpO2：基本稳定
            spo2 = base_spo2 + random.uniform(-0.5, 0.5)
            ts.add_spo2(timestamp, spo2)

        return ts

    def generate_crisis_waveform(
        self,
        patient_id: str,
        session_id: str,
        crisis_type: str = "hypoxia",
        duration_minutes: int = 30,
        crisis_start_minute: int = 10,
        doctor_profile: Optional[DoctorProfile] = None,
        start_time: Optional[datetime] = None
    ) -> Tuple[VitalSignTimeSeries, CrisisEvent]:
        """
        生成危机波形（含心率骤升、血压波动、Spo2下降）
        返回：时序数据 + 危机事件
        """
        if start_time is None:
            start_time = datetime.now()

        ts = VitalSignTimeSeries(
            patient_id=patient_id,
            session_id=session_id,
            start_time=start_time,
            end_time=start_time + timedelta(minutes=duration_minutes)
        )

        crisis_event = CrisisEvent(
            session_id=session_id,
            crisis_id=f"{session_id}_crisis_1",
            start_time=start_time + timedelta(minutes=crisis_start_minute),
            severity=CrisisSeverity.MODERATE if crisis_type == "hypoxia" else CrisisSeverity.SEVERE
        )

        # 基线值
        base_hr = random.randint(65, 85)
        base_sys = random.randint(115, 125)
        base_dia = random.randint(65, 75)
        base_spo2 = random.randint(97, 100)

        num_points = duration_minutes * 12
        crisis_start_point = crisis_start_minute * 12

        for i in range(num_points):
            timestamp = start_time + timedelta(seconds=i * 5)
            minutes_elapsed = i / 12

            if minutes_elapsed < crisis_start_minute:
                # 危机前正常
                hr = base_hr + random.uniform(-5, 5)
                sys = base_sys + random.uniform(-5, 5)
                dia = base_dia + random.uniform(-3, 3)
                spo2 = base_spo2 + random.uniform(-0.5, 0.5)

            elif minutes_elapsed < crisis_start_minute + 3:
                # 危机发展期
                progress = (minutes_elapsed - crisis_start_minute) / 3

                if crisis_type == "hypoxia":
                    # 缺氧：SpO2下降，心率先升后降
                    hr = base_hr + 30 * progress + random.uniform(-5, 5)
                    sys = base_sys - 15 * progress + random.uniform(-5, 5)
                    dia = base_dia - 10 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 20 * progress + random.uniform(-1, 1)

                elif crisis_type == "hemorrhage":
                    # 失血：血压下降，心率代偿性升高
                    hr = base_hr + 40 * progress + random.uniform(-5, 5)
                    sys = base_sys - 30 * progress + random.uniform(-5, 5)
                    dia = base_dia - 20 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 5 * progress + random.uniform(-0.5, 0.5)

                else:
                    hr = base_hr + 25 * progress + random.uniform(-5, 5)
                    sys = base_sys - 15 * progress + random.uniform(-5, 5)
                    dia = base_dia - 10 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 15 * progress + random.uniform(-1, 1)

                crisis_event.start_time = timestamp

            elif minutes_elapsed < crisis_start_minute + 8:
                # 危机持续/干预期
                progress = (minutes_elapsed - crisis_start_minute - 3) / 5

                if crisis_type == "hypoxia":
                    # SpO2 继续下降到最低点
                    hr = base_hr + 30 - 15 * progress + random.uniform(-5, 5)
                    sys = base_sys - 15 + 5 * progress + random.uniform(-5, 5)
                    dia = base_dia - 10 + 5 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 20 - 5 * progress + random.uniform(-1, 1)

                    if progress < 0.5:
                        crisis_event.peak_time = timestamp

                elif crisis_type == "hemorrhage":
                    hr = base_hr + 25 - 10 * progress + random.uniform(-5, 5)
                    sys = base_sys - 30 + 10 * progress + random.uniform(-5, 5)
                    dia = base_dia - 20 + 8 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 5 + 2 * progress + random.uniform(-0.5, 0.5)

                else:
                    hr = base_hr + 25 - 10 * progress + random.uniform(-5, 5)
                    sys = base_sys - 15 + 5 * progress + random.uniform(-5, 5)
                    dia = base_dia - 10 + 3 * progress + random.uniform(-3, 3)
                    spo2 = base_spo2 - 15 + 5 * progress + random.uniform(-1, 1)

            else:
                # 恢复期
                progress = (minutes_elapsed - crisis_start_minute - 8) / 7

                if crisis_type == "hypoxia":
                    # SpO2 恢复，可能有超调
                    overshoot = 2 if random.random() > 0.7 else 0
                    hr = base_hr + 15 * (1 - progress) + random.uniform(-3, 3)
                    sys = base_sys + (5 + overshoot) * (1 - progress) + random.uniform(-3, 3)
                    dia = base_dia + (3 + overshoot) * (1 - progress) + random.uniform(-2, 2)
                    spo2 = base_spo2 + (20 - overshoot) * progress + random.uniform(-0.5, 0.5)

                elif crisis_type == "hemorrhage":
                    hr = base_hr + 15 * (1 - progress) + random.uniform(-3, 3)
                    sys = base_sys - 20 * (1 - progress) + random.uniform(-3, 3)
                    dia = base_dia - 12 * (1 - progress) + random.uniform(-2, 2)
                    spo2 = base_spo2 + 3 * progress + random.uniform(-0.5, 0.5)

                else:
                    hr = base_hr + 15 * (1 - progress) + random.uniform(-3, 3)
                    sys = base_sys + 5 * (1 - progress) + random.uniform(-3, 3)
                    dia = base_dia + 3 * (1 - progress) + random.uniform(-2, 2)
                    spo2 = base_spo2 + 15 * progress + random.uniform(-0.5, 0.5)

                if progress > 0.9:
                    crisis_event.end_time = timestamp

            ts.add_heart_rate(timestamp, max(40, min(180, hr)))
            ts.add_blood_pressure(timestamp, max(70, sys), max(40, dia))
            ts.add_spo2(timestamp, max(70, min(100, spo2)))

        # 干预延迟（如果提供了医生档案）
        if doctor_profile:
            crisis_event.first_response_time = max(10, doctor_profile.response_speed_mean +
                                                   self.np_random.gauss(0, doctor_profile.response_speed_std))
            crisis_event.drug_admin_delay = crisis_event.first_response_time + self.np_random.uniform(5, 15)
            crisis_event.ventilation_start_delay = crisis_event.drug_admin_delay + self.np_random.uniform(10, 30)

        return ts, crisis_event

    def generate_recovery_waveform(
        self,
        patient_id: str,
        session_id: str,
        crisis_start_time: datetime,
        base_values: dict,
        recovery_duration_minutes: int = 10,
        start_time: Optional[datetime] = None
    ) -> VitalSignTimeSeries:
        """
        生成恢复波形（含超调量、振荡）
        """
        if start_time is None:
            start_time = crisis_start_time

        ts = VitalSignTimeSeries(
            patient_id=patient_id,
            session_id=session_id,
            start_time=start_time,
            end_time=start_time + timedelta(minutes=recovery_duration_minutes)
        )

        base_hr = base_values.get("hr", 75)
        base_sys = base_values.get("sys", 120)
        base_dia = base_values.get("dia", 70)
        base_spo2 = base_values.get("spo2", 98)

        num_points = recovery_duration_minutes * 12

        for i in range(num_points):
            timestamp = start_time + timedelta(seconds=i * 5)
            progress = i / num_points

            # 恢复曲线：指数衰减 + 振荡
            oscillation = math.sin(progress * math.pi * 3) * 0.1 * (1 - progress)

            hr = base_hr + (15 * (1 - progress) + oscillation * 10) + random.uniform(-2, 2)
            sys = base_sys + (10 * (1 - progress) + oscillation * 5) + random.uniform(-3, 3)
            dia = base_dia + (5 * (1 - progress) + oscillation * 3) + random.uniform(-2, 2)
            spo2 = base_spo2 - 15 * (1 - progress) + random.uniform(-0.3, 0.3)

            ts.add_heart_rate(timestamp, max(50, min(120, hr)))
            ts.add_blood_pressure(timestamp, max(90, sys), max(50, dia))
            ts.add_spo2(timestamp, max(90, min(100, spo2)))

        return ts

    def generate_doctor_profile(
        self,
        doctor_id: str,
        name: str,
        department: str,
        style: str = "balanced"
    ) -> DoctorProfile:
        """
        生成医生档案（不同风格）
        """
        if style == "fast_responder":
            response_speed_mean = 15.0
            response_speed_std = 5.0
            intervention_aggressiveness = 0.8
            style_label = "fast_responder"
        elif style == "cautious":
            response_speed_mean = 60.0
            response_speed_std = 15.0
            intervention_aggressiveness = 0.3
            style_label = "cautious"
        elif style == "aggressive":
            response_speed_mean = 25.0
            response_speed_std = 8.0
            intervention_aggressiveness = 0.9
            style_label = "aggressive"
        else:  # balanced
            response_speed_mean = 35.0
            response_speed_std = 12.0
            intervention_aggressiveness = 0.5
            style_label = "balanced"

        return DoctorProfile(
            doctor_id=doctor_id,
            name=name,
            department=department,
            response_speed_mean=response_speed_mean,
            response_speed_std=response_speed_std,
            intervention_aggressiveness=intervention_aggressiveness,
            style_label=style_label
        )

    def generate_session_with_crisis(
        self,
        patient_id: str,
        doctor_id: str,
        doctor_name: str,
        department: str,
        crisis_type: str = "hypoxia",
        duration_minutes: int = 30
    ) -> Tuple[VitalSignTimeSeries, CrisisEvent, DoctorProfile]:
        """
        生成完整会话（含危机事件和医生档案）
        """
        session_id = f"session_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # 创建医生档案
        doctor_style = random.choice(["fast_responder", "cautious", "aggressive", "balanced"])
        doctor = self.generate_doctor_profile(doctor_id, doctor_name, department, doctor_style)

        # 生成危机波形
        ts, crisis = self.generate_crisis_waveform(
            patient_id=patient_id,
            session_id=session_id,
            crisis_type=crisis_type,
            duration_minutes=duration_minutes,
            crisis_start_minute=random.randint(8, 15),
            doctor_profile=doctor
        )

        return ts, crisis, doctor


def generate_normal_waveform(patient_id: str, session_id: str,
                             duration_minutes: int = 30,
                             start_time: Optional[datetime] = None) -> VitalSignTimeSeries:
    """快捷函数：生成正常波形"""
    sim = WaveformSimulator()
    return sim.generate_normal_waveform(patient_id, session_id, duration_minutes, start_time)


def generate_crisis_waveform(patient_id: str, session_id: str,
                              crisis_type: str = "hypoxia",
                              duration_minutes: int = 30,
                              crisis_start_minute: int = 10,
                              doctor_profile: Optional[DoctorProfile] = None,
                              start_time: Optional[datetime] = None) -> Tuple[VitalSignTimeSeries, CrisisEvent]:
    """快捷函数：生成危机波形"""
    sim = WaveformSimulator()
    return sim.generate_crisis_waveform(patient_id, session_id, crisis_type,
                                        duration_minutes, crisis_start_minute,
                                        doctor_profile, start_time)


def generate_doctor_profile(doctor_id: str, name: str, department: str,
                            style: str = "balanced") -> DoctorProfile:
    """快捷函数：生成医生档案"""
    sim = WaveformSimulator()
    return sim.generate_doctor_profile(doctor_id, name, department, style)