# 麻醉危机处理质量量化评分与复盘系统

从手麻系统监护仪波形提取麻醉危机时间窗口特征（心率恢复速度、血压超调量、Spo2恢复曲线震荡次数、干预延迟），用无监督聚类将处理质量分为「优/良/差」三档，输出科室级复盘报告和教联反馈建议。

## 核心功能

- **数据模拟层**：模拟监护仪波形数据生成器（心率、血压、Spo2 时序）
- **危机窗口检测器**：从波形时序中自动识别危机时间窗口
- **特征提取引擎**：心率、血压、Spo2、干预延迟四大维度特征提取
- **无监督聚类引擎**：KMeans 将危机处理质量分为「优/良/差」三档
- **CLI 彩色报告**：Rich 彩色输出，支持进度条、表格、状态徽章
- **HTML 可视化看板**：Bootstrap 5 + Chart.js，支持科室摘要、趋势图、雷达图

## 技术栈

- Python 3.8+
- scipy、numpy（数值计算）
- sklearn（聚类分析）
- rich（CLI 彩色输出）
- pandas（数据处理）

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 分析波形数据

```bash
python -m src.cli analyze --input data/samples/crisis_session.json
```

### 生成报告

```bash
python -m src.cli report --input data/outputs/results.json --output report.html
```

### 批量分析

```bash
python -m src.cli batch --input-dir data/samples/ --output-dir data/outputs/
```

## 项目结构

```
anesthesia-crisis-quality-scorer/
├── src/
│   ├── __init__.py
│   ├── models.py              # 数据模型
│   ├── simulator.py           # 波形模拟器
│   ├── crisis_detector.py     # 危机窗口检测
│   ├── feature_vector.py      # 特征向量构建
│   ├── clustering_engine.py   # 聚类评分引擎
│   ├── config.py              # 配置管理
│   ├── validators.py          # 数据验证
│   ├── logging_config.py      # 日志模块
│   ├── batch_analyzer.py      # 批量分析
│   ├── trend_analyzer.py      # 趋势分析
│   ├── education_feedback.py  # 教联反馈
│   ├── reports/
│   │   ├── department_report.py  # 科室级报告
│   │   └── doctor_report.py      # 个人医生报告
│   └── cli/
│       ├── __init__.py
│       ├── commands/
│       │   ├── analyze.py
│       │   ├── report.py
│       │   └── serve.py
│       └── styles.py
├── templates/
│   └── report.html            # HTML报告模板
├── data/
│   └── samples/              # 示例数据
└── tests/                    # 测试套件
```

## 质量评分说明

系统基于无监督聚类将危机处理质量分为三档：

- **优**：处理及时、恢复平稳、无明显超调
- **良**：处理基本规范、恢复较慢或略有波动
- **差**：干预延迟明显、恢复不稳或多次振荡

## 适用场景

- 手术室质控部门月度复盘
- 麻醉科医疗质量评估
- 住院医师规范化培训反馈
- 科室绩效评价参考

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAUqvbWW92zabJdCmN3CSwpsVM6sd` |