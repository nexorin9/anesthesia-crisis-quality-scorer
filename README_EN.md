# Anesthesia Crisis Handling Quality Scoring and Review System

Extracts anesthesia crisis time-window features from anesthesia monitoring waveform data (heart rate recovery speed, blood pressure overshoot, Spo2 recovery curve oscillation count, intervention delay), uses unsupervised clustering to classify handling quality into three levels ("Excellent/Good/Poor"), and outputs department-level review reports and teaching feedback suggestions.

## Core Features

- **Data Simulation Layer**: Monitoring waveform data generator (heart rate, blood pressure, Spo2 time series)
- **Crisis Window Detector**: Automatically identifies crisis time windows from waveform time series
- **Feature Extraction Engine**: Four-dimensional feature extraction for heart rate, blood pressure, Spo2, and intervention delay
- **Unsupervised Clustering Engine**: KMeans classifies crisis handling quality into "Excellent/Good/Poor" three levels
- **CLI Color Report**: Rich color output with progress bars, tables, and status badges
- **HTML Visualization Dashboard**: Bootstrap 5 + Chart.js, supports department summary, trend charts, and radar charts

## Tech Stack

- Python 3.8+
- scipy, numpy (numerical computation)
- sklearn (clustering analysis)
- rich (CLI color output)
- pandas (data processing)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Analyze Waveform Data

```bash
python -m src.cli analyze --input data/samples/crisis_session.json
```

### Generate Report

```bash
python -m src.cli report --input data/outputs/results.json --output report.html
```

### Batch Analysis

```bash
python -m src.cli batch --input-dir data/samples/ --output-dir data/outputs/
```

## Project Structure

```
anesthesia-crisis-quality-scorer/
├── src/
│   ├── __init__.py
│   ├── models.py              # Data models
│   ├── simulator.py           # Waveform simulator
│   ├── crisis_detector.py     # Crisis window detection
│   ├── feature_vector.py      # Feature vector construction
│   ├── clustering_engine.py   # Clustering scoring engine
│   ├── config.py              # Configuration management
│   ├── validators.py          # Data validation
│   ├── logging_config.py      # Logging module
│   ├── batch_analyzer.py      # Batch analysis
│   ├── trend_analyzer.py      # Trend analysis
│   ├── education_feedback.py  # Teaching feedback
│   ├── reports/
│   │   ├── department_report.py  # Department-level report
│   │   └── doctor_report.py      # Individual doctor report
│   └── cli/
│       ├── __init__.py
│       ├── commands/
│       │   ├── analyze.py
│       │   ├── report.py
│       │   └── serve.py
│       └── styles.py
├── templates/
│   └── report.html            # HTML report template
├── data/
│   └── samples/              # Sample data
└── tests/                    # Test suite
```

## Quality Scoring Description

The system uses unsupervised clustering to classify crisis handling quality into three levels:

- **Excellent**: Timely handling, stable recovery, no obvious overshoot
- **Good**: Basically standardized handling, slower recovery or slight fluctuation
- **Poor**: Significant intervention delay, unstable recovery or multiple oscillations

## Applicable Scenarios

- Operating room quality control department monthly review
- Anesthesia department medical quality assessment
- Resident standardized training feedback
- Department performance evaluation reference

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
