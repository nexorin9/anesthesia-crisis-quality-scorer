"""
Reports Module
"""
from .department_report import DepartmentReportGenerator, create_department_report_generator
from .doctor_report import DoctorReportGenerator, create_doctor_report_generator

__all__ = [
    "DepartmentReportGenerator",
    "create_department_report_generator",
    "DoctorReportGenerator",
    "create_doctor_report_generator",
]