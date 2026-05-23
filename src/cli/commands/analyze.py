"""
CLI analyze 命令 - 波形数据分析
读取波形数据文件，执行危机检测和特征提取，输出 CLI 彩色结果
"""
import json
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

# 尝试使用包导入，失败则使用绝对导入（用于 CLI 直接运行）
try:
    from ...models import VitalSignTimeSeries, CrisisEvent
    from ...simulator import WaveformSimulator
    from ...crisis_detector import CrisisWindowDetector
    from ...feature_extractors.hr_extractor import HRFeatureExtractor
    from ...feature_extractors.bp_extractor import BPFeatureExtractor
    from ...feature_extractors.spo2_extractor import Spo2FeatureExtractor
    from ...feature_extractors.intervention_extractor import InterventionDelayExtractor
    from ...feature_vector import FeatureVectorBuilder
    from ...clustering_engine import QualityClusterEngine
except ImportError:
    from src.models import VitalSignTimeSeries, CrisisEvent
    from src.simulator import WaveformSimulator
    from src.crisis_detector import CrisisWindowDetector
    from src.feature_extractors.hr_extractor import HRFeatureExtractor
    from src.feature_extractors.bp_extractor import BPFeatureExtractor
    from src.feature_extractors.spo2_extractor import Spo2FeatureExtractor
    from src.feature_extractors.intervention_extractor import InterventionDelayExtractor
    from src.feature_vector import FeatureVectorBuilder
    from src.clustering_engine import QualityClusterEngine


class AnalyzeCommand:
    """Analyze 命令处理器"""

    def __init__(self, console=None):
        self.console = console
        self.simulator = WaveformSimulator()
        self.detector = CrisisWindowDetector()
        self.hr_extractor = HRFeatureExtractor()
        self.bp_extractor = BPFeatureExtractor()
        self.spo2_extractor = Spo2FeatureExtractor()
        self.intervention_extractor = InterventionDelayExtractor()
        self.feature_builder = FeatureVectorBuilder()
        self.cluster_engine = QualityClusterEngine(n_clusters=3)

    def load_waveform_data(
        self,
        filepath: str,
        file_format: str = "json"
    ) -> Tuple[VitalSignTimeSeries, Optional[CrisisEvent]]:
        """
        从 JSON/CSV 读取波形数据

        Args:
            filepath: 文件路径
            file_format: 文件格式 (json/csv)

        Returns:
            (时序数据, 危机事件，如果有的话)
        """
        if file_format == "json":
            return self._load_json_waveform(filepath)
        elif file_format == "csv":
            return self._load_csv_waveform(filepath)
        else:
            raise ValueError(f"不支持的文件格式: {file_format}")

    def _load_json_waveform(self, filepath: str) -> Tuple[VitalSignTimeSeries, Optional[CrisisEvent]]:
        """从 JSON 文件加载波形数据"""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 解析 VitalSignTimeSeries
        if isinstance(data, dict):
            ts_data = data.get("time_series", data)
        else:
            ts_data = data

        ts = VitalSignTimeSeries(
            patient_id=ts_data.get("patient_id", "unknown"),
            session_id=ts_data.get("session_id", "unknown"),
            start_time=datetime.fromisoformat(ts_data["start_time"]) if "start_time" in ts_data else datetime.now(),
            end_time=datetime.fromisoformat(ts_data["end_time"]) if "end_time" in ts_data else datetime.now()
        )

        # 加载心率数据
        hr_data = ts_data.get("heart_rate", [])
        hr_timestamps = ts_data.get("heart_rate_timestamps", [])
        if isinstance(hr_data, list):
            for i, item in enumerate(hr_data):
                if isinstance(item, dict):
                    ts.add_heart_rate(
                        datetime.fromisoformat(item["timestamp"]),
                        float(item["value"])
                    )
                elif isinstance(item, (int, float)):
                    # 原始浮点数格式，使用时间戳列表
                    timestamp = datetime.now()
                    if hr_timestamps and i < len(hr_timestamps):
                        if isinstance(hr_timestamps[i], str):
                            timestamp = datetime.fromisoformat(hr_timestamps[i])
                        elif isinstance(hr_timestamps[i], datetime):
                            timestamp = hr_timestamps[i]
                    ts.add_heart_rate(timestamp, float(item))

        # 加载血压数据
        bp_data = ts_data.get("blood_pressure_sys", [])
        bp_dia_data = ts_data.get("blood_pressure_dia", [])
        bp_timestamps = ts_data.get("bp_timestamps", [])
        if isinstance(bp_data, list):
            for i, item in enumerate(bp_data):
                if isinstance(item, dict):
                    dia_value = bp_dia_data[i] if isinstance(bp_dia_data, list) and i < len(bp_dia_data) else 80
                    ts.add_blood_pressure(
                        datetime.fromisoformat(item["timestamp"]),
                        float(item["value"]),
                        float(dia_value) if isinstance(dia_value, dict) else dia_value
                    )
                elif isinstance(item, (int, float)):
                    timestamp = datetime.now()
                    if bp_timestamps and i < len(bp_timestamps):
                        if isinstance(bp_timestamps[i], str):
                            timestamp = datetime.fromisoformat(bp_timestamps[i])
                        elif isinstance(bp_timestamps[i], datetime):
                            timestamp = bp_timestamps[i]
                    dia_value = 80
                    if bp_dia_data and i < len(bp_dia_data):
                        dia_value = float(bp_dia_data[i])
                    ts.add_blood_pressure(timestamp, float(item), dia_value)

        # 加载 SpO2 数据
        spo2_data = ts_data.get("spo2", [])
        spo2_timestamps = ts_data.get("spo2_timestamps", [])
        if isinstance(spo2_data, list):
            for i, item in enumerate(spo2_data):
                if isinstance(item, dict):
                    ts.add_spo2(
                        datetime.fromisoformat(item["timestamp"]),
                        float(item["value"])
                    )
                elif isinstance(item, (int, float)):
                    # 原始浮点数格式，使用时间戳列表
                    timestamp = datetime.now()
                    if spo2_timestamps and i < len(spo2_timestamps):
                        if isinstance(spo2_timestamps[i], str):
                            timestamp = datetime.fromisoformat(spo2_timestamps[i])
                        elif isinstance(spo2_timestamps[i], datetime):
                            timestamp = spo2_timestamps[i]
                    ts.add_spo2(timestamp, float(item))

        # 尝试加载危机事件
        crisis_event = None
        if "crisis_event" in data:
            ce_data = data["crisis_event"]
            crisis_event = CrisisEvent(
                session_id=ce_data.get("session_id", ts.session_id),
                crisis_id=ce_data.get("crisis_id", f"{ts.session_id}_crisis"),
                start_time=datetime.fromisoformat(ce_data["start_time"]) if "start_time" in ce_data else ts.start_time
            )

        return ts, crisis_event

    def _load_csv_waveform(self, filepath: str) -> Tuple[VitalSignTimeSeries, Optional[CrisisEvent]]:
        """从 CSV 文件加载波形数据"""
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas 库未安装，无法读取 CSV 文件")

        df = pd.read_csv(filepath)

        ts = VitalSignTimeSeries(
            patient_id=df["patient_id"].iloc[0] if "patient_id" in df.columns else "unknown",
            session_id=df["session_id"].iloc[0] if "session_id" in df.columns else "unknown",
            start_time=datetime.fromisoformat(df["timestamp"].iloc[0]) if "timestamp" in df.columns else datetime.now(),
            end_time=datetime.fromisoformat(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else datetime.now()
        )

        # 假设 CSV 列: timestamp, heart_rate, bp_sys, bp_dia, spo2
        if "timestamp" in df.columns and "heart_rate" in df.columns:
            for _, row in df.iterrows():
                ts.add_heart_rate(
                    datetime.fromisoformat(row["timestamp"]) if isinstance(row["timestamp"], str) else row["timestamp"],
                    float(row["heart_rate"])
                )

        if "bp_sys" in df.columns and "bp_dia" in df.columns:
            for _, row in df.iterrows():
                ts.add_blood_pressure(
                    datetime.fromisoformat(row["timestamp"]) if isinstance(row["timestamp"], str) else row["timestamp"],
                    float(row["bp_sys"]),
                    float(row["bp_dia"])
                )

        if "spo2" in df.columns:
            for _, row in df.iterrows():
                ts.add_spo2(
                    datetime.fromisoformat(row["timestamp"]) if isinstance(row["timestamp"], str) else row["timestamp"],
                    float(row["spo2"])
                )

        return ts, None

    def run_crisis_detection(
        self,
        ts: VitalSignTimeSeries
    ) -> List[Dict[str, Any]]:
        """
        执行危机窗口检测

        Args:
            ts: 生命体征时序数据

        Returns:
            危机窗口列表
        """
        return self.detector.detect_crisis_windows(ts)

    def run_feature_extraction(
        self,
        ts: VitalSignTimeSeries,
        crisis_window: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        执行特征提取

        Args:
            ts: 生命体征时序数据
            crisis_window: 危机窗口

        Returns:
            特征字典 {类型: {特征名: 值}}
        """
        start_idx = crisis_window["start_idx"]
        end_idx = crisis_window["end_idx"]

        # 心率特征 - 使用 extract_all_features 方法
        hr_features = self.hr_extractor.extract_all_features(
            ts, start_idx, end_idx
        )

        # 血压特征 - 使用 extract_all_features 方法
        bp_features = self.bp_extractor.extract_all_features(
            ts, start_idx, end_idx
        )

        # Spo2 特征 - 使用 extract_all_features 方法
        spo2_features = self.spo2_extractor.extract_all_features(
            ts, start_idx, end_idx
        )

        # 干预延迟特征（如果没有干预数据，使用空列表）
        try:
            intervention_features = self.intervention_extractor.extract_all_features(
                ts, start_idx, [], []
            )
        except (TypeError, ValueError):
            # 如果干预数据不可用，返回占位特征
            intervention_features = {
                "first_response_time": None,
                "drug_admin_delay": None,
                "ventilation_start_delay": None,
                "intervention_sequence_score": None,
                "intervention_is_standard": None,
                "intervention_count": 0
            }

        return {
            "hr": hr_features,
            "bp": bp_features,
            "spo2": spo2_features,
            "intervention": intervention_features
        }

    def run_clustering(
        self,
        feature_vectors: List[Dict[str, Dict[str, Any]]]
    ) -> List[str]:
        """
        执行聚类评分

        Args:
            feature_vectors: 特征向量列表

        Returns:
            质量标签列表
        """
        if len(feature_vectors) < 3:
            # 样本太少，无法聚类，返回默认标签
            return ["良"] * len(feature_vectors)

        # 构建特征矩阵
        vectors = []
        for fv in feature_vectors:
            vec = self.feature_builder.build_feature_vector(
                fv.get("hr", {}),
                fv.get("bp", {}),
                fv.get("spo2", {}),
                fv.get("intervention", {})
            )
            vectors.append(vec)

        if len(vectors) < 3:
            return ["良"] * len(feature_vectors)

        # 合并为特征矩阵
        import numpy as np
        X = np.array(vectors)

        # 训练聚类模型
        self.cluster_engine.find_optimal_k(X)
        self.cluster_engine.train_clustering_model(X)

        # 预测
        labels = self.cluster_engine.predict(X)
        return labels

    def _stack_vectors(self, X, vec):
        """堆叠特征向量"""
        import numpy as np
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        return np.vstack([X, vec.reshape(1, -1)])

    def format_cli_output(
        self,
        crisis_windows: List[Dict[str, Any]],
        features: List[Dict[str, Dict[str, Any]]],
        quality_labels: List[str]
    ) -> str:
        """
        Rich 彩色格式化输出

        Args:
            crisis_windows: 危机窗口列表
            features: 特征列表
            quality_labels: 质量标签列表

        Returns:
            格式化的字符串
        """
        output_lines = []

        output_lines.append("")
        output_lines.append("=" * 60)
        output_lines.append("麻醉危机处理质量分析结果")
        output_lines.append("=" * 60)
        output_lines.append("")

        for i, (window, label) in enumerate(zip(crisis_windows, quality_labels)):
            output_lines.append(f"--- 危机事件 {i + 1} ---")

            # 时间信息
            start_time = window.get("start_time")
            if hasattr(start_time, 'strftime'):
                output_lines.append(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

            peak_time = window.get("peak_time")
            if peak_time and hasattr(peak_time, 'strftime'):
                output_lines.append(f"  峰值时间: {peak_time.strftime('%Y-%m-%d %H:%M:%S')}")

            end_time = window.get("end_time")
            if end_time and hasattr(end_time, 'strftime'):
                output_lines.append(f"  结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

            # 质量标签
            label_colors = {"优": "green", "良": "yellow", "差": "red"}
            color = label_colors.get(label, "white")
            output_lines.append(f"  质量评定: [{color}]{label}[/{color}]")

            # SpO2 最低点
            spo2_nadir = window.get("spo2_nadir")
            if spo2_nadir:
                output_lines.append(f"  SpO2 最低点: {spo2_nadir:.1f}%")

            # 心率最大值
            hr_max = window.get("hr_max")
            if hr_max:
                output_lines.append(f"  心率最大值: {hr_max:.0f} bpm")

            output_lines.append("")

        output_lines.append("=" * 60)

        return "\n".join(output_lines)

    def handle_errors(
        self,
        error: Exception,
        context: str = ""
    ) -> None:
        """
        错误处理和提示

        Args:
            error: 异常对象
            context: 错误上下文
        """
        error_msg = f"分析失败"
        if context:
            error_msg += f" ({context})"
        error_msg += f": {str(error)}"

        if self.console:
            self.console.print(f"[bold red]错误:[/bold red] {error_msg}", style="error")
        else:
            print(f"错误: {error_msg}", file=sys.stderr)

    def execute(
        self,
        input_file: str,
        file_format: str = "json",
        output_file: Optional[str] = None,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        执行完整分析流程

        Args:
            input_file: 输入文件路径
            file_format: 文件格式
            output_file: 输出文件路径（可选）
            verbose: 是否显示详细信息

        Returns:
            分析结果字典
        """
        try:
            # 1. 加载数据
            if verbose:
                print(f"加载数据: {input_file}")

            ts, crisis_event = self.load_waveform_data(input_file, file_format)

            if verbose:
                print(f"  - 患者ID: {ts.patient_id}")
                print(f"  - 会话ID: {ts.session_id}")
                print(f"  - 数据点数: {len(ts.spo2)}")

            # 2. 危机检测
            if verbose:
                print("执行危机检测...")

            crisis_windows = self.run_crisis_detection(ts)

            if verbose:
                print(f"  - 检测到 {len(crisis_windows)} 个危机事件")

            if not crisis_windows:
                return {
                    "status": "success",
                    "crisis_count": 0,
                    "message": "未检测到危机事件"
                }

            # 3. 特征提取
            if verbose:
                print("提取特征...")

            all_features = []
            for window in crisis_windows:
                features = self.run_feature_extraction(ts, window)
                all_features.append(features)

            # 4. 聚类评分
            if verbose:
                print("执行质量评分...")

            quality_labels = self.run_clustering(all_features)

            # 5. 格式化输出
            output = self.format_cli_output(crisis_windows, all_features, quality_labels)

            if self.console:
                self.console.print(output)
            else:
                print(output)

            # 6. 保存结果（如果有指定输出文件）
            result = {
                "status": "success",
                "crisis_count": len(crisis_windows),
                "crisis_windows": crisis_windows,
                "features": all_features,
                "quality_labels": quality_labels
            }

            if output_file:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2, default=str)

            return result

        except Exception as e:
            self.handle_errors(e, "波形分析")
            return {
                "status": "error",
                "error": str(e)
            }


def create_analyze_command(console=None) -> AnalyzeCommand:
    """工厂函数：创建 Analyze 命令处理器"""
    return AnalyzeCommand(console=console)