"""
科室级复盘报告生成器
聚合同科室所有医生的危机处理评分，生成科室级复盘报告（平均分、分布、趋势）
"""
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import defaultdict
import numpy as np

from ..models import CrisisEvent, DoctorProfile


class DepartmentReportGenerator:
    """科室级复盘报告生成器"""

    def __init__(self):
        self.department_data: Dict[str, Dict[str, Any]] = {}

    def aggregate_by_department(
        self,
        crisis_events: List[CrisisEvent],
        doctor_profiles: Optional[Dict[str, DoctorProfile]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        按科室聚合评分

        Args:
            crisis_events: 危机事件列表
            doctor_profiles: 医生档案字典 {doctor_id: DoctorProfile}

        Returns:
            按科室聚合的数据字典
        """
        department_events: Dict[str, List[CrisisEvent]] = defaultdict(list)

        for event in crisis_events:
            if event.quality_label is None:
                continue

            # 从 session_id 或 crisis_id 提取科室信息
            # 假设 session_id 格式: "DEPT_XXX_SESSION_YYY" 或医生档案中包含科室
            dept_name = self._extract_department(event, doctor_profiles)
            department_events[dept_name].append(event)

        # 转换为详细统计数据
        self.department_data = {}
        for dept_name, events in department_events.items():
            self.department_data[dept_name] = {
                "department": dept_name,
                "total_crises": len(events),
                "crisis_events": events,
                "quality_distribution": self._compute_quality_distribution(events),
            }

        return self.department_data

    def _extract_department(
        self,
        event: CrisisEvent,
        doctor_profiles: Optional[Dict[str, DoctorProfile]] = None
    ) -> str:
        """从事件或医生档案提取科室名称"""
        # 尝试从 session_id 提取科室信息
        # 格式假设: "DEPT_科室名_SESSION_XXX"
        if "_SESSION_" in event.session_id:
            parts = event.session_id.split("_SESSION_")[0]
            if parts.startswith("DEPT_"):
                return parts[5:] if parts.startswith("DEPT_") else parts
            return parts if parts else "未知科室"

        # 从危机ID提取
        if "_" in event.crisis_id:
            dept_part = event.crisis_id.split("_")[0]
            if len(dept_part) > 0:
                return dept_part

        return "未知科室"

    def _compute_quality_distribution(
        self,
        events: List[CrisisEvent]
    ) -> Dict[str, int]:
        """计算质量等级分布"""
        distribution = {"优": 0, "良": 0, "差": 0}
        for event in events:
            label = event.quality_label
            if label in distribution:
                distribution[label] += 1
        return distribution

    def compute_department_statistics(
        self,
        department: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        计算科室平均分、优良率、超标率

        Args:
            department: 科室名称（None则计算所有科室汇总）

        Returns:
            科室统计数据
        """
        if not self.department_data:
            return {}

        if department:
            dept_data = self.department_data.get(department, {})
        else:
            # 汇总所有科室
            dept_data = self._aggregate_all_departments()

        if not dept_data:
            return {}

        total = dept_data.get("total_crises", 0)
        if total == 0:
            return dept_data

        quality_dist = dept_data.get("quality_distribution", {})

        # 计算优良率 (优 + 良) / 总数
        excellent_rate = quality_dist.get("优", 0) / total
        good_rate = quality_dist.get("良", 0) / total
        poor_rate = quality_dist.get("差", 0) / total
        excellent_good_rate = (quality_dist.get("优", 0) + quality_dist.get("良", 0)) / total

        # 计算平均评分（假设优=3, 良=2, 差=1）
        score_map = {"优": 3, "良": 2, "差": 1}
        total_score = sum(score_map.get(label, 0) * count for label, count in quality_dist.items())
        avg_score = total_score / total if total > 0 else 0

        dept_data["excellent_rate"] = excellent_rate
        dept_data["good_rate"] = good_rate
        dept_data["poor_rate"] = poor_rate
        dept_data["excellent_good_rate"] = excellent_good_rate
        dept_data["average_score"] = avg_score
        dept_data["total_count"] = total

        return dept_data

    def _aggregate_all_departments(self) -> Dict[str, Any]:
        """汇总所有科室数据"""
        all_events: List[CrisisEvent] = []
        total_crises = 0
        quality_dist = {"优": 0, "良": 0, "差": 0}

        for dept_data in self.department_data.values():
            total_crises += dept_data.get("total_crises", 0)
            events = dept_data.get("crisis_events", [])
            all_events.extend(events)

            for label, count in dept_data.get("quality_distribution", {}).items():
                quality_dist[label] += count

        return {
            "department": "全院",
            "total_crises": total_crises,
            "crisis_events": all_events,
            "quality_distribution": quality_dist,
        }

    def generate_trend_data(
        self,
        crisis_events: List[CrisisEvent],
        time_column: str = "start_time",
        freq: str = "M"
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        生成月度趋势数据

        Args:
            crisis_events: 危机事件列表
            time_column: 时间字段名
            freq: 时间频率 ('M' 月, 'W' 周, 'D' 日)

        Returns:
            各科室的趋势数据
        """
        # 按月分组
        monthly_data: Dict[str, Dict[str, List[CrisisEvent]]] = defaultdict(lambda: defaultdict(list))

        for event in crisis_events:
            if event.quality_label is None:
                continue

            # 获取时间
            if time_column == "start_time":
                timestamp = event.start_time
            elif time_column == "peak_time" and event.peak_time:
                timestamp = event.peak_time
            elif time_column == "end_time" and event.end_time:
                timestamp = event.end_time
            else:
                continue

            # 按月分组
            month_key = timestamp.strftime("%Y-%m")
            dept_name = self._extract_department(event, None)
            monthly_data[dept_name][month_key].append(event)

        # 转换为趋势数据
        trend_data: Dict[str, List[Dict[str, Any]]] = {}

        for dept_name, months in monthly_data.items():
            dept_trend = []
            for month_key in sorted(months.keys()):
                events = months[month_key]
                total = len(events)
                quality_dist = self._compute_quality_distribution(events)

                # 计算优良率
                excellent_rate = quality_dist.get("优", 0) / total if total > 0 else 0
                good_rate = quality_dist.get("良", 0) / total if total > 0 else 0

                dept_trend.append({
                    "month": month_key,
                    "total": total,
                    "excellent_count": quality_dist.get("优", 0),
                    "good_count": quality_dist.get("良", 0),
                    "poor_count": quality_dist.get("差", 0),
                    "excellent_rate": excellent_rate,
                    "good_rate": good_rate,
                })

            trend_data[dept_name] = dept_trend

        return trend_data

    def compare_with_baseline(
        self,
        department: str,
        current_stats: Dict[str, Any],
        baseline_stats: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        与历史基线对比

        Args:
            department: 科室名称
            current_stats: 当前统计数据
            baseline_stats: 历史基线数据

        Returns:
            对比结果
        """
        comparison = {
            "department": department,
            "baseline": baseline_stats,
            "current": current_stats,
            "changes": {}
        }

        # 比较优良率
        if "excellent_good_rate" in current_stats and "excellent_good_rate" in baseline_stats:
            baseline_rate = baseline_stats["excellent_good_rate"]
            current_rate = current_stats["excellent_good_rate"]
            change = current_rate - baseline_rate
            comparison["changes"]["excellent_good_rate_change"] = change
            comparison["changes"]["excellent_good_rate_direction"] = "提升" if change > 0 else "下降" if change < 0 else "持平"

        # 比较平均分
        if "average_score" in current_stats and "average_score" in baseline_stats:
            baseline_score = baseline_stats["average_score"]
            current_score = current_stats["average_score"]
            change = current_score - baseline_score
            comparison["changes"]["average_score_change"] = change
            comparison["changes"]["average_score_direction"] = "提升" if change > 0 else "下降" if change < 0 else "持平"

        # 比较总危机数
        if "total_crises" in current_stats and "total_crises" in baseline_stats:
            baseline_total = baseline_stats["total_crises"]
            current_total = current_stats["total_crises"]
            change_ratio = (current_total - baseline_total) / baseline_total if baseline_total > 0 else 0
            comparison["changes"]["total_crises_change_ratio"] = change_ratio

        return comparison

    def format_department_summary(
        self,
        department: str,
        stats: Dict[str, Any],
        include_details: bool = True
    ) -> str:
        """
        格式化科室摘要

        Args:
            department: 科室名称
            stats: 统计数据
            include_details: 是否包含详细统计

        Returns:
            格式化的科室摘要字符串
        """
        lines = []
        lines.append(f"=== {department} ===")
        lines.append(f"总危机数: {stats.get('total_crises', 0)}")

        if "excellent_good_rate" in stats:
            excellent_good_rate = stats["excellent_good_rate"] * 100
            lines.append(f"优良率: {excellent_good_rate:.1f}%")

        if "average_score" in stats:
            avg_score = stats["average_score"]
            lines.append(f"平均评分: {avg_score:.2f}/3.00")

        if include_details:
            quality_dist = stats.get("quality_distribution", {})
            lines.append(f"质量分布: 优={quality_dist.get('优', 0)}, 良={quality_dist.get('良', 0)}, 差={quality_dist.get('差', 0)}")

            if "excellent_rate" in stats:
                lines.append(f"优: {stats['excellent_rate']*100:.1f}%")
            if "poor_rate" in stats:
                lines.append(f"差: {stats['poor_rate']*100:.1f}%")

        return "\n".join(lines)

    def generate_department_report(
        self,
        crisis_events: List[CrisisEvent],
        doctor_profiles: Optional[Dict[str, DoctorProfile]] = None,
        baseline_stats: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        生成完整的科室级复盘报告

        Args:
            crisis_events: 危机事件列表
            doctor_profiles: 医生档案字典
            baseline_stats: 基线统计数据 {科室名: 基线数据}

        Returns:
            完整的科室级报告
        """
        # 聚合科室数据
        self.aggregate_by_department(crisis_events, doctor_profiles)

        # 构建报告
        report = {
            "generated_at": datetime.now().isoformat(),
            "departments": {},
            "summary": {}
        }

        # 计算每个科室的统计
        all_stats = []
        for dept_name in self.department_data.keys():
            stats = self.compute_department_statistics(dept_name)
            report["departments"][dept_name] = {
                "statistics": stats,
                "trend_data": self.generate_trend_data(
                    [e for e in crisis_events if self._extract_department(e, doctor_profiles) == dept_name]
                ).get(dept_name, []),
            }

            # 与基线对比
            if baseline_stats and dept_name in baseline_stats:
                comparison = self.compare_with_baseline(dept_name, stats, baseline_stats[dept_name])
                report["departments"][dept_name]["comparison"] = comparison

            all_stats.append(stats)

        # 计算全院汇总
        if all_stats:
            total_crises = sum(s.get("total_crises", 0) for s in all_stats)
            total_excellent = sum(s.get("quality_distribution", {}).get("优", 0) for s in all_stats)
            total_good = sum(s.get("quality_distribution", {}).get("良", 0) for s in all_stats)
            total_poor = sum(s.get("quality_distribution", {}).get("差", 0) for s in all_stats)

            report["summary"] = {
                "total_departments": len(all_stats),
                "total_crises": total_crises,
                "overall_excellent_good_rate": (total_excellent + total_good) / total_crises if total_crises > 0 else 0,
                "overall_average_score": sum(s.get("average_score", 0) * s.get("total_crises", 0) for s in all_stats) / total_crises if total_crises > 0 else 0
            }

        return report

    def get_top_issues(
        self,
        department: str,
        crisis_events: List[CrisisEvent],
        threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        获取科室主要问题（差评率超过阈值的特征维度）

        Args:
            department: 科室名称
            crisis_events: 危机事件列表
            threshold: 差评率阈值

        Returns:
            问题列表
        """
        dept_events = [e for e in crisis_events if self._extract_department(e, None) == department]
        poor_events = [e for e in dept_events if e.quality_label == "差"]

        if len(poor_events) == 0:
            return []

        issues = []

        # 分析各特征维度的差评率
        feature_analysis = {
            "hr_recovery_speed": ("心率恢复速度", []),
            "hr_overshoot_ratio": ("心率超调量", []),
            "bp_recovery_speed": ("血压恢复速度", []),
            "spo2_intervention_delay": ("干预延迟", []),
        }

        for event in poor_events:
            for feature_name, (label, values) in feature_analysis.items():
                value = getattr(event, feature_name, None)
                if value is not None:
                    values.append(value)

        for feature_name, (label, values) in feature_analysis.items():
            if len(values) > 0:
                avg_value = np.mean(values)
                issue_rate = len(values) / len(poor_events) if len(poor_events) > 0 else 0

                if issue_rate >= threshold:
                    issues.append({
                        "feature": feature_name,
                        "feature_label": label,
                        "issue_rate": issue_rate,
                        "average_value": float(avg_value),
                        "affected_cases": len(values)
                    })

        # 按问题率排序
        issues.sort(key=lambda x: x["issue_rate"], reverse=True)
        return issues


def create_department_report_generator() -> DepartmentReportGenerator:
    """工厂函数：创建科室级报告生成器"""
    return DepartmentReportGenerator()