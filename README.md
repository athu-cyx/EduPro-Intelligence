# EduPro Intelligence

## Student Segmentation and Personalized Course Recommendation System

A data science and machine learning application designed to understand learner behavior and generate personalized course recommendations.

## Project Objectives

- Analyze learner demographics and enrollment behavior.
- Engineer nine learner-level behavioral features.
- Segment learners using unsupervised machine learning.
- Generate personalized course recommendations.
- Evaluate clustering and recommendation performance.
- Present insights through an interactive Streamlit application.

## Dataset

The supplied EduPro workbook contains:

- 3,000 learners
- 60 courses
- 10,000 transactions
- 12 course categories

The project utilizes Users, Courses and Transactions sheets.

## Technologies

Python, Pandas, NumPy, Scikit-learn, SciPy, Plotly, Matplotlib, Streamlit, OpenPyXL, Joblib and Python-docx.

## Machine Learning Methodology

- Learner-level aggregation
- Feature engineering
- StandardScaler normalization
- One-hot categorical encoding
- Sparse enrollment handling
- K-Means clustering
- Hierarchical clustering
- Elbow and silhouette methods
- Principal component analysis for visualization

## Recommendation Engine

| Component | Weight |
|---|---:|
| Content-based filtering | 35% |
| Cluster popularity | 30% |
| Similar learner profiles | 20% |
| Course rating | 15% |

Previously enrolled courses are excluded from recommendations.

## Dashboard Modules

1. Platform Overview
2. Learner Profile Explorer
3. Student Segmentation
4. Personalized Course Recommendations
5. Segment Comparison

The application includes learner selection, category and level filters, personalized learning paths and interactive visualizations.

## Evaluation Metrics

- Silhouette Score
- Intra-Cluster Similarity
- Recommendation Precision@5
- Engagement Lift Proxy

Recommendation evaluation uses a chronological train-test split and a popularity-based baseline.

Actual results are available in reports/evaluation/evaluation_metrics.json.

## Installation on Windows

Open PowerShell inside the extracted EduPro folder.

    python -m venv .venv

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Use the Python version recorded in python_version.txt for environment compatibility.

## Run the Application

    .\.venv\Scripts\python.exe -m streamlit run app.py

Open http://localhost:8501 in a browser.

The submitted processed datasets and model files allow the dashboard to run without retraining.

## Rebuild the Data Science Pipeline

To rebuild the project from the original dataset, place the authorized workbook at:

    data/raw/EduPro Online Platform.xlsx

Run the following commands in order:

    .\.venv\Scripts\python.exe -m src.data_loader
    .\.venv\Scripts\python.exe -m src.data_cleaning
    .\.venv\Scripts\python.exe -m src.eda
    .\.venv\Scripts\python.exe -m src.feature_engineering
    .\.venv\Scripts\python.exe -m src.preprocessing
    .\.venv\Scripts\python.exe -m src.clustering
    .\.venv\Scripts\python.exe -m src.hierarchical
    .\.venv\Scripts\python.exe -m src.recommendation
    .\.venv\Scripts\python.exe -m src.evaluation

## Testing

    .\.venv\Scripts\python.exe tests/final_audit.py
    .\.venv\Scripts\python.exe tests/dashboard_test.py

## Deliverables

- reports/submission/EduPro_Research_Paper.docx
- reports/submission/EduPro_Executive_Summary.docx
- Complete Streamlit application
- Trained machine learning models
- Processed analytical datasets
- Evaluation and testing reports

## Limitations

Enrollment transactions represent an engagement proxy and do not establish actual course completion, retention or learning outcomes.

Recommendation scores are relevance rankings, not probabilities or model accuracy.

Learning paths are based on course categories and levels rather than verified prerequisites.

Course rating timestamps are unavailable.

## Data Privacy

The original raw workbook is excluded from the submission archive by default. Processed files still contain learner identifiers and demographic information. Share them only through authorized submission channels.

This project does not assert any government endorsement or partnership.

