# Telco Customer Churn Prediction

An end-to-end machine learning project for predicting customer churn using IBM's Telco Customer Churn dataset.

The project follows the **CRISP-ML(Q)** methodology and demonstrates a reproducible machine learning workflow, including data preparation, model evaluation, experiment tracking, and data versioning.

## Project Overview

Customer churn is a major challenge for telecommunications companies. Identifying customers who are likely to leave allows businesses to take proactive retention measures.

The objective of this project is to develop and evaluate classification models that predict whether a customer is likely to churn.

## Project Workflow

The project currently covers the following stages:

1. Data loading and quality assessment
2. Data cleaning and preparation
3. Feature definition and train-test splitting
4. Preprocessing with Scikit-learn pipelines
5. Baseline model development
6. Stratified 5-Fold Cross-Validation
7. Model comparison and evaluation
8. Experiment tracking with MLflow and DagsHub
9. Final candidate model training and evaluation

## Dataset

**IBM Telco Customer Churn Dataset**

- 7,043 customer records
- 21 original columns
- Binary target variable: `Churn`
- Target classes: `Yes` and `No`

The original dataset is maintained separately from processed data.

DVC is used to version the raw dataset, while DagsHub provides remote storage for versioned data.

## Models Evaluated

Four classification algorithms were evaluated using Stratified 5-Fold Cross-Validation:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

### Cross-Validation Results

Values represent mean scores and standard deviations across five folds.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8019 ± 0.0132 | 0.6521 ± 0.0286 | 0.5438 ± 0.0457 | 0.5924 ± 0.0333 | 0.8461 ± 0.0140 |
| Decision Tree | 0.7307 ± 0.0067 | 0.4931 ± 0.0130 | 0.5003 ± 0.0354 | 0.4961 ± 0.0169 | 0.6573 ± 0.0117 |
| Random Forest | 0.7854 ± 0.0136 | 0.6272 ± 0.0401 | 0.4756 ± 0.0308 | 0.5404 ± 0.0277 | 0.8179 ± 0.0128 |
| Gradient Boosting | 0.8035 ± 0.0150 | 0.6625 ± 0.0377 | 0.5298 ± 0.0334 | 0.5885 ± 0.0327 | 0.8482 ± 0.0141 |

### Initial Model Selection

Logistic Regression was selected as the initial candidate model because it achieved the highest Recall and F1-score among the evaluated baseline models.

Gradient Boosting achieved slightly higher Accuracy, Precision, and ROC-AUC. Both models remain relevant candidates for further optimization.

## Final Test Set Evaluation

The selected Logistic Regression pipeline was evaluated on a held-out test set containing 20% of the original dataset.

| Metric | Score |
|---|---:|
| Accuracy | 0.8055 |
| Precision | 0.6572 |
| Recall | 0.5588 |
| F1-Score | 0.6040 |
| ROC-AUC | 0.8420 |

The test results provide an independent estimate of the selected model's predictive performance.

## Experiment Tracking

MLflow is used to record model experiments, parameters, evaluation metrics, and model artifacts.

DagsHub hosts the MLflow tracking server and provides access to recorded experiments.

- [DagsHub Repository](https://dagshub.com/Amir-AZB/telco-customer-churn)
- [MLflow Experiments](https://dagshub.com/Amir-AZB/telco-customer-churn.mlflow)

## Tools and Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Git and GitHub
- DVC
- DagsHub
- MLflow

## Repository Structure

```text
telco-customer-churn/
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   └── 02_modeling_and_evaluation.ipynb
│
├── models/
├── reports/
├── src/
│
├── .dvc/
├── .gitignore
├── .dvcignore
└── README.md
```

## Current Project Status

This repository represents an initial portfolio-ready implementation of the churn prediction workflow.

Further improvements may include:

- Hyperparameter optimization
- Decision threshold optimization
- Additional model evaluation
- Model interpretability
- Reusable training and prediction modules
- Model deployment and monitoring

## Reproducibility

The raw dataset is versioned using DVC. Model experiments and artifacts are tracked using MLflow.

To reproduce the workflow, users need Python, the project dependencies, access to the repository, and access to the DVC-managed dataset.

---

**Author:** [Amir-AZB](https://github.com/Amir-AZB)
