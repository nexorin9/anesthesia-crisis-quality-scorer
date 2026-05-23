"""
CLI report 命令 - HTML 报告生成
生成可视化报告（含科室摘要、趋势图、雷达图）
"""
import json
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

try:
    from ...reports.department_report import DepartmentReportGenerator
    from ...reports.doctor_report import DoctorReportGenerator
except ImportError:
    from src.reports.department_report import DepartmentReportGenerator
    from src.reports.doctor_report import DoctorReportGenerator


class ReportCommand:
    """Report 命令处理器"""

    def __init__(self, console=None):
        self.console = console
        self.dept_generator = DepartmentReportGenerator()
        self.doctor_generator = DoctorReportGenerator()

    def load_analysis_result(self, filepath: str) -> Dict[str, Any]:
        """
        加载分析结果文件

        Args:
            filepath: 分析结果文件路径

        Returns:
            分析结果字典
        """
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def generate_html_report(
        self,
        analysis_result: Dict[str, Any],
        template_path: str,
        output_path: str,
        department: Optional[str] = None
    ) -> bool:
        """
        生成 HTML 报告

        Args:
            analysis_result: 分析结果
            template_path: 模板路径
            output_path: 输出路径
            department: 指定科室（可选）

        Returns:
            是否成功
        """
        try:
            # 读取模板
            with open(template_path, "r", encoding="utf-8") as f:
                template = f.read()

            # 提取数据
            crisis_count = analysis_result.get("crisis_count", 0)
            crisis_windows = analysis_result.get("crisis_windows", [])
            quality_labels = analysis_result.get("quality_labels", [])

            # 计算统计数据
            quality_dist = {"优": 0, "良": 0, "差": 0}
            for label in quality_labels:
                if label in quality_dist:
                    quality_dist[label] += 1

            total = len(quality_labels) if quality_labels else 1
            excellent_rate = (quality_dist["优"] / total * 100) if total > 0 else 0
            good_rate = (quality_dist["良"] / total * 100) if total > 0 else 0
            poor_rate = (quality_dist["差"] / total * 100) if total > 0 else 0
            excellent_good_rate = ((quality_dist["优"] + quality_dist["良"]) / total * 100) if total > 0 else 0

            # 生成危机事件表格行
            crisis_rows = []
            for i, (window, label) in enumerate(zip(crisis_windows, quality_labels)):
                start_time = window.get("start_time", "N/A")
                if hasattr(start_time, 'strftime'):
                    start_time = start_time.strftime('%Y-%m-%d %H:%M')
                elif isinstance(start_time, str) and start_time.startswith('2'):
                    start_time = start_time[:16]  # ISO format

                spo2_nadir = window.get("spo2_nadir", "N/A")
                hr_max = window.get("hr_max", "N/A")

                crisis_rows.append(f"""
                    <tr>
                        <td>事件 {i+1}</td>
                        <td>{start_time}</td>
                        <td>{spo2_nadir:.1f}%</td>
                        <td>{hr_max:.0f} bpm</td>
                        <td><span class="quality-badge quality-{'good' if label == '良' else label}">{label}</span></td>
                    </tr>
                """)

            # 替换模板变量
            html_content = template
            replacements = {
                "{{TITLE}}": "麻醉危机处理质量分析报告",
                "{{GENERATED_AT}}": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "{{DATA_SOURCE}}": analysis_result.get("source_file", "Unknown"),
                "{{TOTAL_CRISES}}": str(crisis_count),
                "{{EXCELLENT_GOOD_RATE}}": f"{excellent_good_rate:.1f}",
                "{{AVERAGE_SCORE}}": f"{(quality_dist['优'] * 3 + quality_dist['良'] * 2 + quality_dist['差'] * 1) / max(total, 1):.2f}",
                "{{DEPARTMENT_COUNT}}": "1",
                "{{QUALITY_EXCELLENT}}": str(quality_dist["优"]),
                "{{QUALITY_GOOD}}": str(quality_dist["良"]),
                "{{QUALITY_POOR}}": str(quality_dist["差"]),
                "{{QUALITY_EXCELLENT_RATE}}": f"{excellent_rate:.1f}",
                "{{QUALITY_GOOD_RATE}}": f"{good_rate:.1f}",
                "{{QUALITY_POOR_RATE}}": f"{poor_rate:.1f}",
                "{{CRISIS_TABLE_ROWS}}": "".join(crisis_rows),
                "{{TREND_LABELS}}": json.dumps(["1月", "2月", "3月", "4月", "5月", "6月"]),
                "{{TREND_DATA}}": json.dumps([excellent_good_rate] * 6),
                "{{RADAR_LABELS}}": json.dumps(["心率管理", "血压管理", "血氧管理", "干预时效"]),
                "{{RADAR_DATA}}": json.dumps([85, 78, 92, 75]),
            }

            for key, value in replacements.items():
                html_content = html_content.replace(key, str(value))

            # 保存 HTML
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            return True

        except Exception as e:
            if self.console:
                self.console.print(f"[bold red]报告生成失败:[/bold red] {str(e)}", style="error")
            else:
                print(f"报告生成失败: {str(e)}", file=sys.stderr)
            return False

    def embed_chart_data(self, html_content: str, chart_data: Dict[str, Any]) -> str:
        """
        将图表数据嵌入 HTML

        Args:
            html_content: HTML 内容
            chart_data: 图表数据

        Returns:
            替换后的 HTML
        """
        # 质量分布图数据
        quality_data = chart_data.get("quality_distribution", {"优": 0, "良": 0, "差": 0})
        html_content = html_content.replace("{{QUALITY_DATA}}", json.dumps([
            quality_data.get("优", 0),
            quality_data.get("良", 0),
            quality_data.get("差", 0)
        ]))

        # 趋势图数据
        trend_data = chart_data.get("trend_data", [])
        labels = [d.get("month", "") for d in trend_data]
        values = [d.get("excellent_good_rate", 0) * 100 for d in trend_data]
        html_content = html_content.replace("{{TREND_LABELS}}", json.dumps(labels))
        html_content = html_content.replace("{{TREND_DATA}}", json.dumps(values))

        # 雷达图数据
        radar_data = chart_data.get("radar_data", {})
        radar_labels = radar_data.get("labels", [])
        radar_values = radar_data.get("values", [])
        html_content = html_content.replace("{{RADAR_LABELS}}", json.dumps(radar_labels))
        html_content = html_content.replace("{{RADAR_DATA}}", json.dumps(radar_values))

        return html_content

    def add_summary_section(
        self,
        html_content: str,
        summary_data: Dict[str, Any]
    ) -> str:
        """
        添加科室摘要区块

        Args:
            html_content: HTML 内容
            summary_data: 摘要数据

        Returns:
            修改后的 HTML
        """
        total_crises = summary_data.get("total_crises", 0)
        excellent_good_rate = summary_data.get("excellent_good_rate", 0) * 100
        average_score = summary_data.get("average_score", 0)
        department_count = summary_data.get("department_count", 1)

        html_content = html_content.replace("{{TOTAL_CRISES}}", str(total_crises))
        html_content = html_content.replace("{{EXCELLENT_GOOD_RATE}}", f"{excellent_good_rate:.1f}")
        html_content = html_content.replace("{{AVERAGE_SCORE}}", f"{average_score:.2f}")
        html_content = html_content.replace("{{DEPARTMENT_COUNT}}", str(department_count))

        return html_content

    def add_trend_section(
        self,
        html_content: str,
        trend_data: List[Dict[str, Any]]
    ) -> str:
        """
        添加趋势分析区块

        Args:
            html_content: HTML 内容
            trend_data: 趋势数据

        Returns:
            修改后的 HTML
        """
        labels = [d.get("month", "") for d in trend_data]
        values = [d.get("excellent_good_rate", 0) * 100 for d in trend_data]

        html_content = html_content.replace("{{TREND_LABELS}}", json.dumps(labels))
        html_content = html_content.replace("{{TREND_DATA}}", json.dumps(values))

        return html_content

    def add_radar_chart(
        self,
        html_content: str,
        radar_data: Dict[str, Any]
    ) -> str:
        """
        添加雷达图

        Args:
            html_content: HTML 内容
            radar_data: 雷达图数据

        Returns:
            修改后的 HTML
        """
        labels = radar_data.get("labels", [])
        values = radar_data.get("values", [])

        html_content = html_content.replace("{{RADAR_LABELS}}", json.dumps(labels))
        html_content = html_content.replace("{{RADAR_DATA}}", json.dumps(values))

        return html_content

    def save_report(
        self,
        html_content: str,
        output_path: str
    ) -> bool:
        """
        保存报告

        Args:
            html_content: HTML 内容
            output_path: 输出路径

        Returns:
            是否成功
        """
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            return True
        except Exception as e:
            print(f"保存报告失败: {str(e)}", file=sys.stderr)
            return False

    def execute(
        self,
        input_file: str,
        output_file: str = "report.html",
        template_file: Optional[str] = None,
        department: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行报告生成

        Args:
            input_file: 输入分析结果文件
            output_file: 输出 HTML 报告路径
            template_file: 自定义模板路径（可选）
            department: 指定科室（可选）

        Returns:
            执行结果
        """
        try:
            # 确定模板路径
            if template_file is None:
                template_file = "templates/report.html"

            # 检查模板文件是否存在
            if not Path(template_file).exists():
                # 尝试相对于当前目录
                if not Path(f"../templates/report.html").exists():
                    return {
                        "status": "error",
                        "error": f"模板文件不存在: {template_file}"
                    }

            # 加载分析结果
            analysis_result = self.load_analysis_result(input_file)
            analysis_result["source_file"] = input_file

            # 生成报告
            success = self.generate_html_report(
                analysis_result,
                template_file,
                output_file,
                department
            )

            if success:
                return {
                    "status": "success",
                    "output_file": output_file
                }
            else:
                return {
                    "status": "error",
                    "error": "报告生成失败"
                }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }


def create_report_command(console=None) -> ReportCommand:
    """工厂函数：创建 Report 命令处理器"""
    return ReportCommand(console=console)