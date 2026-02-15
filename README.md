# 🔧 ReliabilityAI – Predictive Maintenance System

**Production-Ready Dual-Stage Machine Learning Microservice for Industrial Failure Detection**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Latest-green.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-orange.svg)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

---

## 📌 Overview

ReliabilityAI is a deployable predictive maintenance system that:

* Predicts machine failure probability
* Classifies failure type
* Assigns operational risk levels
* Generates actionable maintenance recommendations
* Exposes a production-grade FastAPI microservice
* Supports containerized deployment via Docker

The system follows a **dual-stage modeling architecture** to minimize false negatives in safety-critical industrial environments.

---

# 🏗️ System Architecture

```
Raw Sensor Inputs
       ↓
Feature Engineering (40+ domain-driven features)
       ↓
Stage 1 → Binary Failure Detection
       ↓
If Failure Predicted
       ↓
Stage 2 → Failure Type Classification
       ↓
Risk Assessment + Maintenance Recommendation
       ↓
API / Web Interface Response
```

---

# 📊 Model Performance

| Metric                 | Binary Model | Multiclass Model |
| ---------------------- | ------------ | ---------------- |
| ROC-AUC                | 0.99         | -                |
| Accuracy               | 98.6%        | 97.0%            |
| Recall (Failure Class) | 86%          | -                |

### Engineering Decisions

* Severe class imbalance handled via `scale_pos_weight`
* Threshold tuned to 0.3 to improve failure recall
* Feature interactions engineered for mechanical and thermal stress modeling
* Modular separation of training, inference, and API layers

---

# 📦 Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

* 10,000 instances
* Synthetic but industry-representative dataset
* 6 primary sensor inputs
* 5 independent failure modes
* Binary and multiclass targets

Reference:

> Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. International Conference on Artificial Intelligence for Industries.

Note: The dataset is synthetic. Real-world deployment would require validation on live industrial sensor streams.

---

# 🚀 Quick Start

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/aditya-kr86/ReliabilityAI-Predictive-Maintenance.git
cd ReliabilityAI-Predictive-Maintenance
```

---

# ⚡ Option A — One-Command Startup (Recommended)

For Linux / macOS:

```bash
chmod +x start.sh
./start.sh
```

This script will:

* Create a virtual environment (if missing)
* Install dependencies (if needed)
* Train models (if not already trained)
* Start the FastAPI server

Access the service at:

```
http://localhost:8000
```

---

# ⚡ Option B — Manual Setup

## Environment Setup

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Train Models (First Time Only)

```bash
python -m src.train
```

---

## Start Server

```bash
python -m api.main
```

---

# 🌐 Web Interface

The built-in UI provides:

* Preconfigured industrial test scenarios
* Real-time failure probability visualization
* Risk categorization (Minimal → Critical)
* Maintenance guidance
* Model confidence display

Designed for rapid validation and live demonstrations.

---

# 🔌 API Usage

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{
  "type": "M",
  "air_temperature": 305,
  "process_temperature": 320,
  "rotational_speed": 1200,
  "torque": 65,
  "tool_wear": 240
}'
```

API Documentation:

```
http://localhost:8000/docs
```

Health Check:

```
http://localhost:8000/health
```

---

# 🐳 Docker Deployment

## Build Image

```bash
docker build -t reliability-ai .
```

## Run Container

```bash
docker run -p 8000:8000 reliability-ai
```

Access at:

```
http://localhost:8000
```

---

# 📁 Project Structure

```
ReliabilityAI-Predictive-Maintenance/
│
├── api/
│   ├── main.py
│   └── schema.py
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   └── inference.py
│
├── static/
│   └── index.html
│
├── models/
├── start.sh
├── Dockerfile
├── requirements.txt
└── README.md
```

---

# ⚠️ Limitations

* Dataset is synthetic
* No live streaming sensor ingestion
* Model drift monitoring not implemented (future enhancement)
* Not validated on real industrial systems

---

# 🎯 Demonstrated Skills

* Advanced feature engineering
* Cost-sensitive classification
* Imbalance handling
* Model architecture design
* FastAPI microservice development
* API documentation
* Docker containerization
* Production-ready repository structuring
* Automation via startup scripting

---

# 🛠 Requirements

* Python 3.10+
* 2GB RAM minimum
* Docker (optional)

---

# 📈 Project Scope

ReliabilityAI demonstrates the transition from:

Research Dataset
→ Engineered ML Pipeline
→ Production Inference Engine
→ REST Microservice
→ Containerized Deployment

Designed to reflect real-world AI engineering workflows.
