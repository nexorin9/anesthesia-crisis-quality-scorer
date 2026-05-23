"""
个人医生报告生成器
为单个医生生成个人危机处理质量报告（含详细特征分解和雷达图数据）
"""
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import numpy as np

from ..models import CrisisEvent, DoctorProfile


class DoctorReportGenerator:
    """个人医生报告生成器"""

    def __init__(self):
        self.doctor_data: Dict[str, Dict[str, Any]] = {}

    def build_doctor_profile(
        self,
        doctor_id: str,
        crisis_events: List[CrisisEvent],
        existing_profile: Optional[DoctorProfile] = None
    ) -> Dict[str, Any]:
        """
        构建医生画像（含风格标签）

        Args:
            doctor_id: 医生ID
            crisis_events: 该医生的危机事件列表
            existing_profile: 已有医生档案

        Returns:
            医生画像字典
        """
        profile = {
            "doctor_id": doctor_id,
            "total_crises": len(crisis_events),
            "style_label": self._infer_style_label(crisis_events),
            "response_time_stats": self._compute_response_time_stats(crisis_events),
            "intervention_pattern": self._analyze_intervention_pattern(crisis_events),
        }

        if existing_profile:
            profile["name"] = existing_profile.name
            profile["department"] = existing_profile.department
            profile["baseline"] = {
                "hr_recovery": existing_profile.baseline_hr_recovery,
                "bp_recovery": existing_profile.baseline_bp_recovery,
                "spo2_recovery": existing_profile.baseline_spo2_recovery,
            }

        return profile

    def _infer_style_label(self, events: List[CrisisEvent]) -> str:
        """从危机事件推断医生风格标签"""
        if not events:
            return "未知"

        # 分析响应时间和干预模式
        fast_response_count = 0
        slow_response_count = 0

        for event in events:
            if event.first_response_time is not None:
                if event.first_response_time < 30:
                    fast_response_count += 1
                elif event.first_response_time > 60:
                    slow_response_count += 1

        fast_ratio = fast_response_count / len(events) if len(events) > 0 else 0

        if fast_ratio > 0.7:
            return "快速响应型"
        elif fast_ratio < 0.3:
            return "谨慎型"
        else:
            return "标准型"

    def _compute_response_time_stats(self, events: List[CrisisEvent]) -> Dict[str, float]:
        """计算响应时间统计"""
        response_times = [
            e.first_response_time
            for e in events
            if e.first_response_time is not None
        ]

        if not response_times:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}

        return {
            "mean": float(np.mean(response_times)),
            "std": float(np.std(response_times)),
            "min": float(np.min(response_times)),
            "max": float(np.max(response_times)),
            "median": float(np.median(response_times)),
        }

    def _analyze_intervention_pattern(self, events: List[CrisisEvent]) -> Dict[str, Any]:
        """分析干预模式"""
        intervention_counts = []
        standard_intervention_count = 0

        for event in events:
            if event.intervention_sequence:
                intervention_counts.append(len(event.intervention_sequence))
                # 检查是否符合标准顺序
                if self._is_standard_sequence(event.intervention_sequence):
                    standard_intervention_count += 1

        avg_interventions = np.mean(intervention_counts) if intervention_counts else 0
        standard_ratio = standard_intervention_count / len(events) if len(events) > 0 else 0

        return {
            "average_intervention_count": float(avg_interventions),
            "standard_sequence_ratio": float(standard_ratio),
        }

    def _is_standard_sequence(self, sequence: List[str]) -> bool:
        """检查干预顺序是否符合标准"""
        # 标准顺序: 识别危机 -> 初步处理 -> 药物治疗 -> 升级处理
        # 这里简化判断
        if len(sequence) < 2:
            return False

        # 检查是否有基本的干预步骤
        has_basic = any(kw in sequence[0].lower() for kw in ["recogn", "detect", "alert", "危机", "识别"])
        return has_basic

    def compute_personal_statistics(
        self,
        doctor_id: str,
        crisis_events: List[CrisisEvent]
    ) -> Dict[str, Any]:
        """
        计算个人平均分、标准差、趋势

        Args:
            doctor_id: 医生ID
            crisis_events: 该医生的危机事件列表

        Returns:
            个人统计数据
        """
        if not crisis_events:
            return {}

        # 质量分布
        quality_dist = {"优": 0, "良": 0, "差": 0}
        for event in crisis_events:
            if event.quality_label in quality_dist:
                quality_dist[event.quality_label] += 1

        total = len(crisis_events)

        # 计算评分 (优=3, 良=2, 差=1)
        score_map = {"优": 3, "良": 2, "差": 1}
        scores = [score_map.get(e.quality_label, 0) for e in crisis_events if e.quality_label]
        avg_score = np.mean(scores) if scores else 0
        std_score = np.std(scores) if scores else 0

        # 趋势分析（按时间排序）
        sorted_events = sorted(crisis_events, key=lambda e: e.start_time)
        mid = len(sorted_events) // 2
        if mid > 0:
            first_half_scores = [score_map.get(e.quality_label, 0) for e in sorted_events[:mid] if e.quality_label]
            second_half_scores = [score_map.get(e.quality_label, 0) for e in sorted_events[mid:] if e.quality_label]
            first_avg = np.mean(first_half_scores) if first_half_scores else 0
            second_avg = np.mean(second_half_scores) if second_half_scores else 0
            trend_direction = "提升" if second_avg > first_avg else "下降" if second_avg < first_avg else "持平"
            trend_magnitude = second_avg - first_avg
        else:
            trend_direction = "持平"
            trend_magnitude = 0

        return {
            "doctor_id": doctor_id,
            "total_crises": total,
            "quality_distribution": quality_dist,
            "excellent_rate": quality_dist["优"] / total if total > 0 else 0,
            "good_rate": quality_dist["良"] / total if total > 0 else 0,
            "poor_rate": quality_dist["差"] / total if total > 0 else 0,
            "average_score": float(avg_score),
            "std_score": float(std_score),
            "trend_direction": trend_direction,
            "trend_magnitude": float(trend_magnitude),
        }

    def generate_feature_breakdown(
        self,
        doctor_id: str,
        crisis_events: List[CrisisEvent]
    ) -> Dict[str, Dict[str, Any]]:
        """
        生成各特征维度分解

        Args:
            doctor_id: 医生ID
            crisis_events: 该医生的危机事件列表

        Returns:
            各特征维度的统计数据
        """
        breakdown = {}

        # 心率特征
        hr_features = {
            "recovery_speed": [],
            "overshoot_ratio": [],
            "oscillation_count": [],
            "stabilization_time": []
        }

        # 血压特征
        bp_features = {
            "recovery_speed": [],
            "overshoot_ratio": [],
            "oscillation_count": []
        }

        # Spo2特征
        spo2_features = {
            "drop_depth": [],
            "intervention_delay": [],
            "reoxygenation_rate": []
        }

        # 干预特征
        intervention_features = {
            "first_response_time": [],
            "drug_admin_delay": [],
            "ventilation_start_delay": []
        }

        for event in crisis_events:
            if event.hr_recovery_speed is not None:
                hr_features["recovery_speed"].append(event.hr_recovery_speed)
            if event.hr_overshoot_ratio is not None:
                hr_features["overshoot_ratio"].append(event.hr_overshoot_ratio)
            if event.hr_oscillation_count is not None:
                hr_features["oscillation_count"].append(event.hr_oscillation_count)
            if event.hr_stabilization_time is not None:
                hr_features["stabilization_time"].append(event.hr_stabilization_time)

            if event.bp_recovery_speed is not None:
                bp_features["recovery_speed"].append(event.bp_recovery_speed)
            if event.bp_overshoot_ratio is not None:
                bp_features["overshoot_ratio"].append(event.bp_overshoot_ratio)
            if event.bp_oscillation_count is not None:
                bp_features["oscillation_count"].append(event.bp_oscillation_count)

            if event.spo2_drop_depth is not None:
                spo2_features["drop_depth"].append(event.spo2_drop_depth)
            if event.spo2_intervention_delay is not None:
                spo2_features["intervention_delay"].append(event.spo2_intervention_delay)
            if event.reoxygenation_rate is not None:
                spo2_features["reoxygenation_rate"].append(event.reoxygenation_rate)

            if event.first_response_time is not None:
                intervention_features["first_response_time"].append(event.first_response_time)
            if event.drug_admin_delay is not None:
                intervention_features["drug_admin_delay"].append(event.drug_admin_delay)
            if event.ventilation_start_delay is not None:
                intervention_features["ventilation_start_delay"].append(event.ventilation_start_delay)

        # 计算各维度的统计
        breakdown["heart_rate"] = self._compute_feature_stats(hr_features)
        breakdown["blood_pressure"] = self._compute_feature_stats(bp_features)
        breakdown["spo2"] = self._compute_feature_stats(spo2_features)
        breakdown["intervention"] = self._compute_feature_stats(intervention_features)

        return breakdown

    def _compute_feature_stats(self, features: Dict[str, List[float]]) -> Dict[str, Any]:
        """计算特征统计"""
        stats = {}
        for feature_name, values in features.items():
            if values:
                stats[feature_name] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "median": float(np.median(values)),
                    "count": len(values)
                }
            else:
                stats[feature_name] = {"mean": 0, "std": 0, "min": 0, "max": 0, "median": 0, "count": 0}
        return stats

    def compare_with_peers(
        self,
        doctor_id: str,
        doctor_stats: Dict[str, Any],
        peer_stats: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        与同科室同事对比

        Args:
            doctor_id: 医生ID
            doctor_stats: 该医生的统计数据
            peer_stats: 同事统计数据 {doctor_id: stats}

        Returns:
            对比结果
        """
        if not peer_stats or doctor_id not in peer_stats:
            return {}

        peer_list = [sid for sid in peer_stats.keys() if sid != doctor_id]
        if not peer_list:
            return {}

        # 计算同事平均值
        peer_avg_scores = [peer_stats[sid].get("average_score", 0) for sid in peer_list]
        peer_avg_excellent_rate = np.mean([peer_stats[sid].get("excellent_rate", 0) for sid in peer_list])
        peer_avg_response_time = np.mean([
            peer_stats[sid].get("response_time_stats", {}).get("mean", 0)
            for sid in peer_list
            if peer_stats[sid].get("response_time_stats")
        ])

        doctor_avg_score = doctor_stats.get("average_score", 0)
        doctor_excellent_rate = doctor_stats.get("excellent_rate", 0)
        doctor_response_time = doctor_stats.get("response_time_stats", {}).get("mean", 0)

        return {
            "doctor_id": doctor_id,
            "peer_average_score": float(np.mean(peer_avg_scores)) if peer_avg_scores else 0,
            "peer_average_excellent_rate": float(peer_avg_excellent_rate),
            "peer_average_response_time": float(peer_avg_response_time),
            "score_vs_peer": doctor_avg_score - float(np.mean(peer_avg_scores)) if peer_avg_scores else 0,
            "excellent_rate_vs_peer": doctor_excellent_rate - float(peer_avg_excellent_rate),
            "response_time_vs_peer": doctor_response_time - float(peer_avg_response_time) if peer_avg_response_time else 0,
            "percentile": self._compute_percentile(doctor_avg_score, peer_avg_scores),
        }

    def _compute_percentile(self, score: float, peer_scores: List[float]) -> float:
        """计算得分百分位"""
        if not peer_scores:
            return 50.0

        sorted_scores = sorted(peer_scores)
        rank = sum(1 for s in sorted_scores if s < score)
        percentile = (rank / len(sorted_scores)) * 100
        return percentile

    def format_doctor_summary(
        self,
        doctor_id: str,
        profile: Dict[str, Any],
        stats: Dict[str, Any],
        breakdown: Dict[str, Dict[str, Any]],
        peer_comparison: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        格式化医生摘要

        Args:
            doctor_id: 医生ID
            profile: 医生画像
            stats: 个人统计
            breakdown: 特征分解
            peer_comparison: 同事对比

        Returns:
            格式化的医生摘要
        """
        lines = []
        lines.append(f"=== 医生 {doctor_id} 个人报告 ===")

        # 基本信息
        if "name" in profile:
            lines.append(f"姓名: {profile['name']}")
        if "department" in profile:
            lines.append(f"科室: {profile['department']}")

        lines.append(f"风格标签: {profile.get('style_label', '未知')}")
        lines.append(f"总危机数: {stats.get('total_crises', 0)}")

        # 评分
        if "average_score" in stats:
            lines.append(f"平均评分: {stats['average_score']:.2f}/3.00")

        if "excellent_rate" in stats:
            lines.append(f"优: {stats['excellent_rate']*100:.1f}%")
            lines.append(f"良: {stats.get('good_rate', 0)*100:.1f}%")
            lines.append(f"差: {stats.get('poor_rate', 0)*100:.1f}%")

        # 趋势
        if "trend_direction" in stats:
            lines.append(f"趋势: {stats['trend_direction']} ({stats.get('trend_magnitude', 0):+.2f})")

        # 响应时间
        if "response_time_stats" in profile:
            rt_stats = profile["response_time_stats"]
            lines.append(f"平均响应时间: {rt_stats.get('mean', 0):.1f}s (±{rt_stats.get('std', 0):.1f}s)")

        # 同事对比
        if peer_comparison:
            pct = peer_comparison.get("percentile", 0)
            lines.append(f"科室百分位: {pct:.0f}%")

        return "\n".join(lines)

    def generate_radar_chart_data(
        self,
        doctor_id: str,
        breakdown: Dict[str, Dict[str, Any]],
        baseline: Optional[Dict[str, Dict[str, float]]] = None
    ) -> Dict[str, Any]:
        """
        生成雷达图数据

        Args:
            doctor_id: 医生ID
            breakdown: 特征分解
            baseline: 基线数据（用于归一化）

        Returns:
            雷达图所需的数据
        """
        # 定义雷达图维度
        dimensions = [
            {"key": "heart_rate", "label": "心率管理", "features": ["recovery_speed", "overshoot_ratio"]},
            {"key": "blood_pressure", "label": "血压管理", "features": ["recovery_speed", "overshoot_ratio"]},
            {"key": "spo2", "label": "血氧管理", "features": ["drop_depth", "reoxygenation_rate"]},
            {"key": "intervention", "label": "干预时效", "features": ["first_response_time"]},
        ]

        radar_data = {
            "doctor_id": doctor_id,
            "labels": [],
            "datasets": []
        }

        # 计算各维度得分（归一化到 0-100）
        dimension_scores = []

        for dim in dimensions:
            dim_key = dim["key"]
            dim_breakdown = breakdown.get(dim_key, {})

            if dim_key == "heart_rate":
                # 心率：恢复速度越快越好，超调量越低越好
                recovery_speed = dim_breakdown.get("recovery_speed", {}).get("mean", 50)
                overshoot = dim_breakdown.get("overshoot_ratio", {}).get("mean", 1.0)
                score = 100 - min(recovery_speed / 2, 50) - max((overshoot - 1.0) * 20, 0)
                dimension_scores.append(max(score, 0))

            elif dim_key == "blood_pressure":
                recovery_speed = dim_breakdown.get("recovery_speed", {}).get("mean", 50)
                overshoot = dim_breakdown.get("overshoot_ratio", {}).get("mean", 1.0)
                score = 100 - min(recovery_speed / 2, 50) - max((overshoot - 1.0) * 20, 0)
                dimension_scores.append(max(score, 0))

            elif dim_key == "spo2":
                drop_depth = dim_breakdown.get("drop_depth", {}).get("mean", 10)
                reox_rate = dim_breakdown.get("reoxygenation_rate", {}).get("mean", 1.0)
                score = 100 - min(drop_depth * 5, 50) + min(reox_rate * 10, 20)
                dimension_scores.append(max(min(score, 100), 0))

            elif dim_key == "intervention":
                response_time = dim_breakdown.get("first_response_time", {}).get("mean", 60)
                score = 100 - min(response_time, 100)
                dimension_scores.append(max(score, 0))

            radar_data["labels"].append(dim["label"])

        radar_data["datasets"].append({
            "label": doctor_id,
            "data": dimension_scores,
            "backgroundColor": "rgba(54, 162, 235, 0.2)",
            "borderColor": "rgba(54, 162, 235, 1)",
            "borderWidth": 2,
        })

        return radar_data

    def generate_doctor_report(
        self,
        doctor_id: str,
        crisis_events: List[CrisisEvent],
        doctor_profile: Optional[DoctorProfile] = None,
        peer_stats: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        生成完整的个人医生报告

        Args:
            doctor_id: 医生ID
            crisis_events: 该医生的危机事件列表
            doctor_profile: 医生档案
            peer_stats: 同事统计数据

        Returns:
            完整的个人医生报告
        """
        # 构建医生画像
        profile = self.build_doctor_profile(doctor_id, crisis_events, doctor_profile)

        # 计算个人统计
        stats = self.compute_personal_statistics(doctor_id, crisis_events)

        # 生成特征分解
        breakdown = self.generate_feature_breakdown(doctor_id, crisis_events)

        # 同事对比
        peer_comparison = None
        if peer_stats:
            peer_comparison = self.compare_with_peers(doctor_id, stats, peer_stats)

        # 雷达图数据
        radar_data = self.generate_radar_chart_data(doctor_id, breakdown)

        return {
            "generated_at": datetime.now().isoformat(),
            "doctor_id": doctor_id,
            "profile": profile,
            "statistics": stats,
            "feature_breakdown": breakdown,
            "peer_comparison": peer_comparison,
            "radar_chart_data": radar_data,
        }


def create_doctor_report_generator() -> DoctorReportGenerator:
    """工厂函数：创建个人医生报告生成器"""
    return DoctorReportGenerator()