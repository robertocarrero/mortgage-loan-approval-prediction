# Mortgage Loan Approval Prediction

**Machine Learning | Data Analytics | Predictive Modeling | Financial Risk Analysis**

## Project Overview

This project explores the application of machine learning to predict mortgage loan origination or denial using publicly available Home Mortgage Disclosure Act (HMDA) data.

The objective is to identify key factors influencing mortgage lending outcomes, compare classification algorithms, and evaluate their effectiveness in supporting data-driven financial decision-making.

Developed as a collaborative machine learning project at the University of Florida, the project covers the complete data science workflow, from exploratory data analysis and feature engineering to model optimization and evaluation.

## Dataset

The original HMDA dataset contains over 13.5 million records and approximately 90 features, including:

- Applicant income and financial characteristics
- Loan amounts and underwriting terms
- Debt-to-income and loan-to-value ratios
- Property and geographic information
- Applicant demographic characteristics

A subset of the original dataset was used for model development and evaluation.

The target variable, `action_taken`, was filtered to create a binary classification problem:

- **Class 1:** Loan originated
- **Class 3:** Loan denied

## Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn, XGBoost, CatBoost |
| Deep Learning | TensorFlow, Keras |
| Class Balancing | imbalanced-learn, SMOTE |
| Development Environment | Google Colab, Jupyter Notebook |

## Exploratory Data Analysis

Exploratory data analysis was conducted to understand the dataset's characteristics, identify patterns, and detect potential data quality issues.

The analysis included:

- Target class distribution and class imbalance
- Numerical and categorical feature distributions
- Missing values and duplicate observations
- Financial and demographic characteristics
- Feature relevance and potential data leakage

## Data Preprocessing and Feature Engineering

The preprocessing workflow included:

- Duplicate removal and missing value imputation
- Removal of features with excessive missing values
- Standardization of numerical variables
- One-hot encoding of categorical variables
- SMOTE to address class imbalance
- Training and testing data partitioning

Feature engineering introduced additional financial indicators, including an affordability index and an income-to-area-income ratio.

The preprocessing workflow transformed 23 selected features into 57 encoded features for model development.

## Machine Learning Models

Eight classification model families were implemented and evaluated.

| Model | Approach |
|---|---|
| Logistic Regression | Baseline classification |
| Random Forest | Bootstrap aggregation and ensemble learning |
| AdaBoost | Adaptive boosting |
| XGBoost | Gradient boosting |
| CatBoost | Gradient boosting |
| Support Vector Machines | Linear, Gaussian and polynomial kernels |
| K-Nearest Neighbors | Distance-based classification |
| Neural Networks | Deep learning with TensorFlow and Keras |

## Model Optimization and Evaluation

Models were evaluated using classification metrics and visualization techniques, including:

- Accuracy
- Precision and recall
- Macro F1-score
- Confusion matrices
- ROC curves and AUC
- Training and validation performance

Hyperparameter optimization was performed using GridSearchCV, RandomizedSearchCV, and customized Neural Network experiments.

Macro F1-score was prioritized during several tuning experiments to account for the imbalanced target distribution.

Neural Network experiments explored different architectures, activation functions, optimizers, dropout, batch normalization, and early stopping.

## Data Leakage Investigation

One of the most significant findings was the identification of potential data leakage associated with the `rate_spread` variable.

Initial Random Forest feature importance analysis revealed that rate spread accounted for approximately 60% of total feature importance. Since its reporting is associated with loan outcomes, its inclusion raised concerns about inflated predictive performance.

Removing this feature prompted further model evaluation across the project and provided more realistic estimates of predictive performance.

After removing rate spread, debt-to-income ratio emerged as the most important Random Forest feature in the corresponding experiment.

SMOTE was also incorporated within cross-validation pipelines during selected tuning experiments to reduce the risk of leakage during resampling.

## Key Findings

- Feature selection and data quality significantly influenced predictive performance.
- Removing rate spread reduced potentially inflated model performance.
- Debt-to-income ratio, loan amount, and applicant income emerged as important predictors in the Random Forest analysis.
- Random Forest hyperparameter tuning achieved comparable performance while reducing the number of decision trees by 50%.
- Ensemble learning, kernel-based classification, and Neural Networks provided different approaches to modeling complex lending outcomes.
- Class imbalance required evaluation beyond traditional accuracy metrics.

## Individual Contributions

- Developed and optimized Random Forest classification models.
- Contributed substantially to Neural Network implementation, architecture design, hyperparameter tuning, and evaluation.
- Identified potential data leakage through feature importance analysis, prompting team-wide model reevaluation.
- Participated in exploratory data analysis, feature engineering, and comparative model analysis.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/robertocarrero/mortgage-loan-approval-prediction.git
cd mortgage-loan-approval-prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open `Mortgage_Loan_Approval_Prediction.ipynb` using Google Colab or Jupyter Notebook.

The notebook retrieves the dataset directly from Hugging Face. Downloading and processing the dataset may require significant memory and execution time.

## Limitations and Future Improvements

- Fit all preprocessing transformations exclusively on training data.
- Standardize evaluation procedures across all models.
- Improve experimental reproducibility through consistent random seeds.
- Evaluate additional potential sources of data leakage.
- Investigate model explainability, fairness, and potential lending biases.

This project is intended for educational and research purposes rather than production lending decisions.

## Academic Information

University of Florida

Introduction to Machine Learning | Fall 2026

Collaborative Academic Project
