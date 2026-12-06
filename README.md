# ⚽ Football Injury & Fatigue Analytics

An end-to-end sports analytics and machine learning project for monitoring football players' training workload, fatigue, sleep quality, and experimental injury-reporting risk.

Built using **Python, Pandas, Scikit-learn, and Streamlit**, with real athlete-monitoring data from the SoccerMon dataset.

> **Disclaimer:** This is a research and portfolio prototype. The machine learning predictions are experimental and should not be used for medical decisions or professional injury-risk assessments.

---

## Project Overview

Football clubs collect large amounts of data about their players, including training workload, fatigue, sleep quality, and injury history.

Analyzing this information can help sports scientists and performance analysts understand player workload and recovery patterns.

This project develops a data-driven system that:

- Monitors player fatigue and training workload.
- Analyzes sleep quality and recovery indicators.
- Identifies trends in historical athlete-monitoring data.
- Uses machine learning to investigate future injury-reporting events.
- Provides an interactive dashboard for player-level analysis.

The main objective is to demonstrate how data science and machine learning techniques can be applied to football performance analytics.

---

## Features

### 1. Player Workload Monitoring

- Daily training workload visualization.
- Seven-day cumulative workload calculations.
- Historical workload trends.
- Player-specific performance monitoring.

### 2. Fatigue & Recovery Analysis

- Daily self-reported fatigue.
- Seven-day average fatigue.
- Sleep quality monitoring.
- Seven-day average sleep quality.
- Monitoring coverage indicators.

### 3. Experimental Injury Prediction

- Injury-report preprocessing.
- Identification of possible injury-reporting episodes.
- Feature engineering using historical player data.
- Logistic Regression classification.
- Random Forest classification.
- Model comparison and performance evaluation.

### 4. Interactive Dashboard

The Streamlit dashboard provides:

- Player selection.
- Date-range filtering.
- Training workload charts.
- Fatigue monitoring.
- Sleep quality visualization.
- Monitoring coverage statistics.
- Experimental machine learning classification scores.

---

## Dataset

This project uses the **SoccerMon dataset**, which contains athlete-monitoring information collected from elite women's football teams in Norway during the 2020 and 2021 seasons.

### Data Sources

The analysis uses the subjective monitoring data, including:

| Dataset | Description |
|---------|-------------|
| fatigue.csv | Daily self-reported fatigue |
| daily_load.csv | Daily training workload |
| sleep_quality.csv | Self-reported sleep quality |
| injury.csv | Injury-related reports |

### Dataset Reference

Midoglu et al. (2024).

*A large-scale multivariate soccer athlete health, performance, and position monitoring dataset.*

Scientific Data, 11, 553.

Research paper:

https://doi.org/10.1038/s41597-024-03386-x

Dataset:

https://doi.org/10.5281/zenodo.10033832

The dataset is distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0).

All credit for the original data belongs to its authors.

---

## Project Architecture

```text
              SoccerMon Dataset
                     |
                     v
              Data Exploration
                     |
                     v
             Data Preprocessing
                     |
                     v
             Feature Engineering
                     |
          +----------+----------+
          |                     |
          v                     v
   Fatigue & Workload      Injury Prediction
       Analytics            ML Models
          |                     |
          +----------+----------+
                     |
                     v
             Streamlit Dashboard
                     |
                     v
           Player Monitoring
             & Visualization
```

---

## Data Preprocessing

The preprocessing pipeline includes:

1. Loading and exploring the original datasets.
2. Identifying missing values.
3. Reshaping datasets from wide to long format.
4. Converting timestamps to datetime objects.
5. Merging player-monitoring datasets.
6. Parsing injury-report JSON data.
7. Removing duplicate injury entries.
8. Investigating repeated injury reports.
9. Constructing experimental injury-reporting labels.

### Injury Episode Identification

Repeated injury reports may describe the same ongoing condition.

To investigate this issue, the project uses an experimental rule:

A possible new reporting episode is identified when:

- It is the first observed report for a player and body location.
- More than seven days have passed since the previous report for that player and body location.

A 14-day threshold was also investigated.

**Important:** These rules identify possible reporting episodes, not medically confirmed new injuries.

---

## Feature Engineering

The machine learning models use five features:

| Feature | Description |
|---------|-------------|
| workload_7d | Total workload during the previous seven days |
| fatigue_7d | Average reported fatigue during the previous seven days |
| sleep_quality_7d | Average reported sleep quality during the previous seven days |
| fatigue_reports_7d | Number of available fatigue reports |
| sleep_reports_7d | Number of available sleep-quality reports |

Features are calculated separately for each player.

The implementation uses:

- `groupby()`
- `rolling()`
- `shift()`
- `transform()`

The `shift(1)` operation ensures that historical features exclude the current day's measurements.

### Prediction Target

The experimental target is defined as:

```text
injury_target = 1

If at least one possible new injury-reporting
episode occurs within the following seven days.
```

Otherwise, the target is assigned `0` when no such report is recorded in the available future window.

The final seven days of each player's timeline remain unlabeled because a complete prediction horizon is unavailable.

Missing injury reports do not necessarily prove that a player was injury-free.

---

## 🤖 Machine Learning

Two classification algorithms were evaluated.

### Logistic Regression

A baseline classification algorithm selected for:

- Interpretability.
- Computational efficiency.
- Suitability for an initial binary classification experiment.

The implementation includes:

- StandardScaler.
- Balanced class weights.
- Scikit-learn Pipeline.

### Random Forest

An ensemble learning algorithm that can capture nonlinear relationships between features.

The implementation includes:

- 200 decision trees.
- Maximum tree depth of 5.
- Minimum leaf size of 10.
- Balanced class weights.

### Training Strategy

The project uses chronological data splits rather than randomly mixing observations from different periods.

A seven-day gap is introduced between training and evaluation periods to reduce overlap between future-label windows.

The validation period was selected after examining the temporal distribution of positive observations. Therefore, the reported validation results are exploratory rather than confirmatory.

---

## Model Evaluation

Because injury-reporting events are relatively rare, the dataset is highly imbalanced.

Accuracy alone is not sufficient to evaluate classification performance.

The following metrics were used:

- Precision
- Recall
- F1-score
- Average Precision (AP)
- Confusion Matrix

### Exploratory Validation Results

| Metric | Logistic Regression | Random Forest |
|--------|---------------------|---------------|
| Average Precision | **0.0732** | 0.0487 |
| Precision | 0.0369 | **0.0396** |
| Recall | **0.8235** | 0.4314 |
| F1-score | 0.0707 | **0.0725** |

Logistic Regression achieved the highest Average Precision and Recall on the exploratory validation period.

It was therefore selected as the prototype model.

### Earlier Chronological Test Results

Logistic Regression achieved:

| Metric | Result |
|--------|--------|
| Test observations | 5,063 |
| Positive observations | 34 |
| Average Precision | 0.0237 |
| Dummy baseline AP | 0.0067 |
| Positive-class Precision | ~0.017 |
| Positive-class Recall | ~0.676 |

Confusion matrix:

```text
                 Predicted
                  0      1

Actual 0        3724   1305
Actual 1          11     23
```

Although Logistic Regression outperformed the dummy baseline in Average Precision, the absolute performance remained limited.

The test period contained only five player-date reporting events across four players.

Consequently, these results do not establish reliable generalization to independent injuries.

---

## Streamlit Dashboard

The project includes an interactive dashboard implemented using Streamlit.

### Dashboard Components

**Player Overview**

Displays the latest available:

- Daily workload.
- Seven-day workload.
- Average fatigue.
- Average sleep quality.

**Training Workload**

Visualizes daily workload and seven-day workload history.

**Fatigue Monitoring**

Displays historical fatigue values and rolling averages.

**Sleep Quality**

Visualizes sleep quality trends over time.

**Monitoring Coverage**

Shows how many fatigue and sleep reports are available within the historical seven-day window.

**Experimental ML Score**

Displays the model's classification score for the selected player and date.

The score is not a calibrated medical injury probability.

---

## Technologies

### Programming Language

- Python

### Data Processing

- Pandas
- NumPy

### Machine Learning

- Scikit-learn
- Logistic Regression
- Random Forest

### Data Visualization

- Matplotlib
- Streamlit

### Development Tools

- Visual Studio Code
- Jupyter Notebook
- Git
- GitHub

---

## Project Structure

```text
Football-Injury-Prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── models/
│   └── injury_prediction_model.pkl
│
├── data/
│   ├── raw/
│   └── processed/
│
└── src/
```

The raw and processed datasets are excluded from Git version control.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/denisaradu28/football-injury-prediction.git
cd football-injury-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the SoccerMon subjective monitoring dataset from:

https://doi.org/10.5281/zenodo.10033832

Extract the required CSV files into:

```text
data/raw/
```

The notebook expects:

```text
data/raw/fatigue.csv
data/raw/daily_load.csv
data/raw/sleep_quality.csv
data/raw/injury.csv
```

### 5. Prepare the Data

Open:

```text
notebooks/01_data_exploration.ipynb
```

Run the notebook cells sequentially using the project environment.

This generates:

```text
data/processed/football_player_data.csv
```

It also trains and saves the machine learning model.

The notebook uses relative paths and assumes its working directory is `notebooks/`.

### 6. Launch the Dashboard

From the repository root:

```bash
streamlit run app.py
```

The application will usually be available at:

```text
http://localhost:8501
```

---

## Limitations

This project is an experimental sports analytics prototype.

Several limitations must be considered.

### 1. Limited Injury Events

The dataset contains relatively few independent injury-reporting events.

Multiple positive observations may correspond to the same future event.

### 2. Missing Monitoring Data

Many player-days do not contain fatigue or sleep reports.

Missing information cannot automatically be interpreted as zero fatigue or perfect recovery.

### 3. Experimental Injury Labels

New injury-reporting episodes were identified using a time-gap heuristic.

The resulting labels are not clinically verified injury onsets.

### 4. Class Imbalance

Positive observations represent a small percentage of the dataset.

This makes prediction challenging and limits the usefulness of accuracy as an evaluation metric.

### 5. Temporal Distribution

Positive observations are unevenly distributed across the monitoring period.

This limits the reliability of model comparisons on later periods.

### 6. Limited Predictive Performance

The models generate many false-positive alerts.

Their outputs should not be used to guide real-world medical or training decisions.

### 7. Uncalibrated Scores

The model's classification scores are not validated clinical probabilities.

---

## Future Improvements

Potential extensions include:

- Event-level injury prediction evaluation.
- More robust temporal cross-validation.
- Improved monitoring-coverage validation.
- Additional workload and recovery features.
- Player-specific historical baselines.
- Probability calibration.
- Explainable AI techniques.
- Automated preprocessing pipelines.
- Additional football performance datasets.

---

## Project Purpose

The primary objective of this project is to demonstrate practical skills in:

- Sports Data Analytics.
- Data Cleaning and Preprocessing.
- Exploratory Data Analysis.
- Feature Engineering.
- Machine Learning.
- Model Evaluation.
- Interactive Data Visualization.
- End-to-End Python Application Development.

The project also demonstrates an interest in applying computer science and artificial intelligence to football performance analysis.

---

## Author

**Denisa Radu**

Computer Science Student

Interested in:

- Sports Analytics
- Football Technology
- Machine Learning
- Data Science
- Software Engineering

**GitHub:** https://github.com/denisaradu28

---

## License & Attribution

The project uses the SoccerMon dataset, distributed under the Creative Commons Attribution 4.0 International license.

Original dataset authors retain credit for their work.

The application is intended for educational, research demonstration, and portfolio purposes only.
