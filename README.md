# IBM Employee Attrition Analytics

**Author:** Sema | Exploratory data science and machine learning portfolio project

## Overview

This project explores employee attrition patterns, compares salary prediction models as a machine learning exercise, and develops a binary classification model for attrition analysis. It combines workforce analytics, statistics, data visualization, machine learning, and responsible business interpretation.

This is an educational project, not an official IBM, WMATA, or university analysis.

## Dataset

- 1,470 records and 35 original variables
- 237 positive attrition outcomes (16.12%)
- 1,233 negative outcomes (83.88%)
- No missing values or duplicate employee numbers in the supplied CSV

**Data reference:** [IBM HR Analytics Employee Attrition & Performance, Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset). The data card describes a fictional dataset created by IBM data scientists. The original download provenance of the supplied copy has not been independently established. Review the dataset's terms and verify your source before redistributing it. The raw CSV is intentionally not included in this project.

Income is treated as a numeric measure; dollar-style labels used in the learning notebook are illustrative because the referenced data card does not specify a currency.

## Methods

1. Data quality checks and descriptive statistics
2. Salary distributions, quartiles, IQR and outlier investigation
3. Attrition rates by employee characteristics and correlation heatmaps
4. Simple and multiple linear regression, Ridge and SGD
5. Binary encoding, stratified 80/20 train/test split, standardization and Logistic Regression
6. Class-weight adjustment for imbalance; confusion matrices, precision, recall, F1 and ROC-AUC
7. Five-fold cross-validation on the training data
8. Standardized coefficient interpretation, recommendations and limitations

## Key findings

- The observed attrition rate was 30.53% among overtime employees versus 10.44% among employees without overtime.
- Sales Representatives had the highest observed job-role attrition rate (39.76%).
- Overtime had the largest absolute standardized coefficient among the six selected predictors in the balanced classification model.
- These patterns are associations, not evidence of causation.

### Salary regression

| Model | RMSE (income units) | R² |
|---|---:|---:|
| Simple Linear Regression | 2,969.91 | 0.5964 |
| Multiple Linear Regression | 1,517.34 | 0.8947 |
| Ridge Regression | 1,516.96 | 0.8947 |
| SGD Regression | 1,518.71 | 0.8945 |

The major improvement came from adding relevant features. The three multiple-feature models had similar held-out error.

### Attrition classification

| Metric | Original Logistic Regression | Balanced Logistic Regression |
|---|---:|---:|
| Accuracy | 85.37% | 72.45% |
| Precision | 75.00% | 34.26% |
| Recall | 12.77% | 78.72% |
| F1 | 21.82% | 47.74% |
| ROC-AUC | 0.7702 | 0.7782 |
| 5-fold CV ROC-AUC | 0.7447 | 0.7429 |
| 5-fold CV F1 | 0.1981 | 0.4244 |

At the default threshold, the balanced model identified 37 of 47 actual positive cases instead of 6 of 47, at the cost of increasing false positives from 2 to 71. The two models have similar ranking ability; the trade-off should inform further threshold and model selection rather than establish a universally superior model.

## How to reproduce

The cleaned notebook was run successfully from top to bottom against the supplied dataset using Python 3.12 and the library versions in `requirements.txt`. Its 116 code cells completed without errors and reproduced the original model results.

1. Download the dataset from the referenced data card, after reviewing its terms.
2. Save the CSV in the notebook's working directory. The notebook accepts either:
   - `IBM-HR-Analytics-Employee-Attrition-Performance.csv`
   - `WA_Fn-UseC_-HR-Employee-Attrition.csv`
3. Install the dependencies in a Python 3.12 environment:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Open `IBM_Employee_Attrition_Analysis.ipynb` in Jupyter or Google Colab. In Colab, upload the CSV through the Files panel first.
5. Run all cells in sequence. When using newer package versions, small numerical differences may occur.

## Responsible use and limitations

The dataset is fictional, lacks evidence of causal relationships, and cannot establish prospective performance in a real organization. The test set was examined during model development as part of this learning exercise; independent validation, calibration, threshold selection and fairness review are needed before any operational use. Age is a sensitive workforce attribute. The analysis is intended for aggregate workforce planning and constructive retention research, not adverse individual employment decisions.

## Files

- `IBM_Employee_Attrition_Analysis.ipynb` — complete annotated notebook, executed outputs and visualizations
- `requirements.txt` — tested Python package versions
- `README.md` — project overview and reproduction instructions
