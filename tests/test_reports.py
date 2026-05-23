"""测试科室级报告生成器"""
import pytest
from datetime import datetime
from src.reports.department_report import DepartmentReportGenerator
from src.models import CrisisEvent, CrisisSeverity


def test_department_aggregation():
    """测试按科室聚合功能"""
    generator = DepartmentReportGenerator()

    # 创建测试危机事件
    events = [
        CrisisEvent(
            session_id="ICUC_SESSION_001",
            crisis_id="ICUC_CRISIS_001",
            start_time=datetime(2024, 1, 1, 10, 0),
            severity=CrisisSeverity.MODERATE,
            quality_label="优"
        ),
        CrisisEvent(
            session_id="ICUC_SESSION_002",
            crisis_id="ICUC_CRISIS_002",
            start_time=datetime(2024, 1, 2, 10, 0),
            severity=CrisisSeverity.MODERATE,
            quality_label="良"
        ),
        CrisisEvent(
            session_id="SURGERY_SESSION_001",
            crisis_id="SURGERY_CRISIS_001",
            start_time=datetime(2024, 1, 3, 10, 0),
            severity=CrisisSeverity.MODERATE,
            quality_label="差"
        ),
    ]

    result = generator.aggregate_by_department(events)

    assert "ICUC" in result or "SURGERY" in result
    assert len(result) >= 2


def test_quality_distribution():
    """测试质量分布计算"""
    from src.reports.department_report import DepartmentReportGenerator
    from src.models import CrisisEvent, CrisisSeverity

    generator = DepartmentReportGenerator()

    events = [
        CrisisEvent(
            session_id="TEST_SESSION_001",
            crisis_id="TEST_CRISIS_001",
            start_time=datetime(2024, 1, 1),
            severity=CrisisSeverity.MODERATE,
            quality_label="优"
        ),
        CrisisEvent(
            session_id="TEST_SESSION_002",
            crisis_id="TEST_CRISIS_002",
            start_time=datetime(2024, 1, 2),
            severity=CrisisSeverity.MODERATE,
            quality_label="优"
        ),
        CrisisEvent(
            session_id="TEST_SESSION_003",
            crisis_id="TEST_CRISIS_003",
            start_time=datetime(2024, 1, 3),
            severity=CrisisSeverity.MODERATE,
            quality_label="良"
        ),
    ]

    dist = generator._compute_quality_distribution(events)

    assert dist["优"] == 2
    assert dist["良"] == 1
    assert dist["差"] == 0


if __name__ == "__main__":
    test_department_aggregation()
    test_quality_distribution()
    print("All tests passed!")