"""
测试波形数据模型和模拟层
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from src.models import VitalSignTimeSeries, VitalSignType, CrisisEvent, DoctorProfile
from src.simulator import WaveformSimulator, generate_normal_waveform, generate_crisis_waveform


def test_vital_sign_time_series():
    """测试VitalSignTimeSeries"""
    ts = VitalSignTimeSeries(
        patient_id="P001",
        session_id="S001",
        start_time=datetime.now(),
        end_time=datetime.now() + timedelta(minutes=30)
    )

    ts.add_heart_rate(datetime.now(), 75.0)
    ts.add_blood_pressure(datetime.now(), 120.0, 80.0)
    ts.add_spo2(datetime.now(), 98.0)

    assert len(ts.heart_rate) == 1
    assert len(ts.blood_pressure_sys) == 1
    assert len(ts.spo2) == 1
    print("✓ VitalSignTimeSeries test passed")


def test_crisis_event():
    """测试CrisisEvent"""
    crisis = CrisisEvent(
        session_id="S001",
        crisis_id="C001",
        start_time=datetime.now(),
        severity=CrisisEvent.severity.MODERATE
    )
    assert crisis.session_id == "S001"
    assert crisis.crisis_id == "C001"
    print("✓ CrisisEvent test passed")


def test_doctor_profile():
    """测试DoctorProfile"""
    doctor = DoctorProfile(
        doctor_id="D001",
        name="张医生",
        department="麻醉科",
        response_speed_mean=30.0,
        response_speed_std=10.0,
        intervention_aggressiveness=0.7,
        style_label="fast_responder"
    )
    assert doctor.doctor_id == "D001"
    assert doctor.style_label == "fast_responder"
    print("✓ DoctorProfile test passed")


def test_waveform_simulator_normal():
    """测试生成正常波形"""
    sim = WaveformSimulator(seed=42)
    ts = sim.generate_normal_waveform(
        patient_id="P001",
        session_id="S001",
        duration_minutes=10
    )

    assert len(ts.heart_rate) == 10 * 12  # 每分钟12个点
    assert len(ts.spo2) == 10 * 12
    assert ts.patient_id == "P001"
    print(f"✓ Normal waveform generated: {len(ts.heart_rate)} HR points, {len(ts.spo2)} SpO2 points")


def test_waveform_simulator_crisis():
    """测试生成危机波形"""
    sim = WaveformSimulator(seed=42)
    ts, crisis = sim.generate_crisis_waveform(
        patient_id="P001",
        session_id="S001",
        crisis_type="hypoxia",
        duration_minutes=20,
        crisis_start_minute=10
    )

    assert len(ts.heart_rate) == 20 * 12
    assert crisis.start_time is not None
    assert crisis.session_id == "S001"
    print(f"✓ Crisis waveform generated with {len(ts.heart_rate)} HR points")
    print(f"  Crisis start: {crisis.start_time}, peak: {crisis.peak_time}, end: {crisis.end_time}")


def test_waveform_simulator_doctor_profile():
    """测试医生档案生成"""
    sim = WaveformSimulator()
    doctor = sim.generate_doctor_profile(
        doctor_id="D001",
        name="李医生",
        department="麻醉科",
        style="fast_responder"
    )

    assert doctor.doctor_id == "D001"
    assert doctor.style_label == "fast_responder"
    assert doctor.response_speed_mean < 30.0
    print(f"✓ Doctor profile generated: {doctor.style_label}, response_mean={doctor.response_speed_mean}")


def test_generate_session_with_crisis():
    """测试完整会话生成"""
    sim = WaveformSimulator(seed=123)
    ts, crisis, doctor = sim.generate_session_with_crisis(
        patient_id="P001",
        doctor_id="D001",
        doctor_name="王医生",
        department="麻醉科",
        crisis_type="hypoxia",
        duration_minutes=15
    )

    assert len(ts.heart_rate) == 15 * 12
    assert crisis.first_response_time is not None
    assert crisis.first_response_time > 0
    assert doctor.style_label is not None
    print(f"✓ Full session generated: {len(ts.heart_rate)} points, response_time={crisis.first_response_time:.1f}s")


if __name__ == "__main__":
    print("Running waveform data model tests...")
    print()
    test_vital_sign_time_series()
    test_crisis_event()
    test_doctor_profile()
    test_waveform_simulator_normal()
    test_waveform_simulator_crisis()
    test_waveform_simulator_doctor_profile()
    test_generate_session_with_crisis()
    print()
    print("All tests passed! ✓")