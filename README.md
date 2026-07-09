# ATHENA – AI-Powered Athlete Intelligence Platform

## Overview

ATHENA is an end-to-end AI-powered athlete intelligence platform designed to support evidence-based coaching decisions through injury risk prediction, explainable AI, counterfactual analysis, causal inference, and intelligent coaching recommendations.

The platform integrates machine learning, explainable AI, data engineering, causal analytics, and an interactive dashboard to provide actionable insights for coaches, performance analysts, and sports organizations.

---

## Key Features

### Injury Risk Prediction

Predicts athlete injury risk using machine learning models (Logistic Regression, Random Forest, XGBoost, LightGBM) trained on workload, recovery, fatigue, sleep, and wellness metrics.

### Explainable AI

Explains individual and global predictions using SHAP, surfacing the key risk drivers behind each athlete's score.

### Counterfactual Analysis

Generates actionable "what-if" scenarios (e.g. reduce workload, increase sleep) that show how specific changes would lower an athlete's injury risk, using DiCE.

### Causal Analysis

Explores cause-effect relationships between training variables and injury outcomes using DoWhy and EconML, rather than relying on correlation alone.

### AI Coach Assistant

An agent-based assistant (LangChain + RAG) that interprets risk scores and generates athlete-specific coaching summaries and recommendations.

### Athlete Intelligence Dashboard

Interactive Streamlit interface for athlete overviews, risk prediction, explainability, and recommendations.

### PostgreSQL Integration

Persistence and storage layer built on PostgreSQL and SQLAlchemy.

### Automated Testing

Test suite covering data pipelines, models, explainability, causality, agents, and the dashboard (140 tests).

---

## System Architecture

```text
ATHENA
│
├── Dashboard Layer
│   ├── Home
│   ├── Athlete Overview
│   ├── Injury Prediction
│   ├── Explainability
│   ├── Counterfactuals
│   ├── Causality
│   └── Coach Assistant
│
├── Agent Layer
│   ├── Data Agent
│   ├── Prediction Agent
│   ├── Recommendation Agent
│   └── Coach Agent
│
├── ML Layer
│   ├── Model Training
│   ├── Prediction
│   ├── Explainability
│   └── Evaluation
│
├── Feature Engineering
│   ├── Workload Features
│   ├── Recovery Features
│   └── Fatigue Features
│
├── Database Layer
│   ├── PostgreSQL
│   ├── SQLAlchemy Models
│   └── Repositories
│
└── Testing Layer
    └── Pytest
```

---

## Technology Stack

### Backend

- Python 3.13
- SQLAlchemy
- PostgreSQL
- Pandas
- NumPy

### Machine Learning

- Scikit-Learn
- XGBoost
- LightGBM

### Explainable AI

- SHAP

### Counterfactual AI

- DiCE

### Causal Inference

- DoWhy
- EconML

### LLM & RAG

- LangChain
- Sentence Transformers
- FAISS

### Frontend

- Streamlit

### Testing

- Pytest

---

## Project Structure

```text
ATHENA/
│
├── src/
│   ├── agents/
│   ├── causality/
│   ├── counterfactuals/
│   ├── dashboard/
│   ├── database/
│   ├── data_ingestion/
│   ├── data_processing/
│   ├── data_validation/
│   ├── explainability/
│   ├── feature_engineering/
│   ├── llm/
│   ├── ml/
│   ├── models/
│   ├── pipelines/
│   └── utils/
│
├── tests/
├── notebooks/
├── configs/
├── models_artifacts/
├── data/
├── reports/
│
├── main.py
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd ATHENA
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Database Configuration

Create PostgreSQL database:

```sql
CREATE DATABASE athena;
```

Copy `.env.example` to `.env` and set your database credentials and any required API keys.

Initialize database:

```bash
python main.py --mode init
```

---

## Running the Application

### Train models

```bash
python main.py --mode train
```

### Run predictions

```bash
python main.py --mode predict
```

### Run causal analysis

```bash
python main.py --mode causal
```

### Launch the dashboard

```bash
streamlit run src/dashboard/home.py
```

Then open:

```text
http://localhost:8501
```

---

## Available Dashboard Pages

| Page | Description |
|---|---|
| Home | Project overview and navigation hub |
| Athlete Overview | Athlete profiles, injury history, training metrics |
| Injury Prediction | Injury risk scores and risk categories |
| Explainability | Feature importance and model reasoning (SHAP) |
| Counterfactual Analysis | Risk-reduction scenarios and recommendations |
| Causal Analysis | Causal relationships and treatment effects |
| Coach Assistant | AI-generated coaching reports and athlete summaries |

---

## Running Tests

Execute the full test suite:

```bash
pytest
```

The suite includes 140 tests covering database integration, the prediction engine, explainability, counterfactual analysis, causal analysis, the coach assistant, and the dashboard.

---

## Example Workflow

```text
1. Collect athlete data
2. Validate data quality
3. Generate features
4. Train model
5. Predict injury risk
6. Explain prediction
7. Generate counterfactuals
8. Perform causal analysis
9. Generate coach recommendations
10. Support coaching decisions
```

---

## Business Value

ATHENA enables:

- Early identification of injury risk
- Improved athlete monitoring
- Data-driven coaching decisions
- Explainable and transparent AI outputs
- Reduced training-related injury exposure
- Better athlete performance management

---

## Future Enhancements

- Authentication and role management
- Cloud deployment
- Docker support
- PDF report generation
- Real-time data ingestion
- Integration with wearable devices
- Enhanced recommendation engine
- Multi-team management
- Multi-sport support
- API layer

---

## Author

**Srikanth Nelluri**
Quality Assurance Engineer Intern @ Quandela
MSc Software Engineering
EPITA – School of Engineering and Computer Science
Paris, France

---

## License

This project is intended for educational, research, and portfolio purposes.
