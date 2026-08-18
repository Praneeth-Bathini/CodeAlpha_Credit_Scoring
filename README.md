# Credit Scoring Model using Machine Learning

## CodeAlpha Machine Learning Internship - Task 1

## Project Overview

This project develops a machine learning-based credit scoring system to predict whether a loan applicant is likely to default.

The model uses financial and credit-related information such as annual income, debt-to-income ratio, loan amount, FICO score, employment length, loan purpose, and home ownership.

Multiple classification algorithms are trained and compared to identify the best-performing credit risk model.

---

## Objective

The objective of this project is to predict creditworthiness using historical financial and credit-related information.

The project compares:

* Logistic Regression
* Decision Tree
* Random Forest

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC

---

## Dataset

The project uses the Lending Club Loan Dataset prepared for loan-granting and credit-risk modeling.

The dataset contains more than 1.3 million loan records.

### Download Dataset

The complete dataset can be downloaded from Kaggle:

https://www.kaggle.com/datasets/wordsforthewise/lending-club/data


### Important Features

| Feature            | Description             |
| ------------------ | ----------------------- |
| `revenue`          | Annual income           |
| `dti_n`            | Debt-to-income ratio    |
| `loan_amnt`        | Requested loan amount   |
| `fico_n`           | FICO credit score       |
| `experience_c`     | Lending Club experience |
| `emp_length`       | Employment length       |
| `purpose`          | Purpose of the loan     |
| `home_ownership_n` | Home ownership status   |
| `Default`          | Target variable         |

### Target Variable

`Default`

* `0` = Fully Paid / No Default
* `1` = Default

---

## Machine Learning Workflow

```text
Dataset
   |
   v
Data Cleaning
   |
   v
Feature Engineering
   |
   v
Exploratory Data Analysis
   |
   v
Stratified Sampling
   |
   v
Train/Test Split
   |
   v
Data Preprocessing
   |
   +---------------------+
   |                     |
   v                     v
Logistic Regression   Decision Tree
   |                     |
   +----------+----------+
              |
              v
        Random Forest
              |
              v
       Model Evaluation
              |
              v
   Precision / Recall
   F1-Score / ROC-AUC
              |
              v
       Best Model
              |
              v
     Credit Risk Prediction
```

---

## Feature Engineering

The project creates additional financial features to improve the representation of an applicant's financial position:

* Income-to-loan ratio
* Loan-to-income percentage
* Estimated annual debt
* Monthly income

These features help the machine learning models understand the relationship between income, debt, and the requested loan amount.

---

## Data Preprocessing

The following preprocessing techniques are applied:

* Duplicate record removal
* Missing-value handling
* Numerical feature imputation using the median
* Categorical feature imputation using the most frequent value
* Numerical feature standardization
* Categorical feature encoding using One-Hot Encoding

The dataset contains more than 1.3 million records. A stratified sample of 300,000 records is used for model training to maintain the original default distribution while keeping model training practical on a local system.

---

## Machine Learning Models

### 1. Logistic Regression

Used as a baseline classification algorithm for predicting loan default risk.

### 2. Decision Tree

Used to capture nonlinear relationships between financial and credit-related features.

### 3. Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve prediction performance and robustness.

---

## Model Evaluation

The models are evaluated using:

### Accuracy

Measures the overall percentage of correctly classified loan applications.

### Precision

Measures the proportion of predicted default cases that are actually defaults.

### Recall

Measures the proportion of actual default cases that are correctly identified.

### F1-Score

Provides a balance between Precision and Recall.

### ROC-AUC

Measures the model's ability to distinguish between default and non-default cases.

---

## Model Results

The models were evaluated on a separate test set containing 60,000 records.

| Model                   |   Accuracy |  Precision |     Recall |   F1-Score |  ROC-AUC |
| ----------------------- | ---------- | -----------| ---------- | -----------|----------|
| Logistic Regression     |  0.6049    | 0.2814     | 0.6290     | 0.3888     | 0.6614   |
| Random Forest           |  0.6248    | 0.2869     | 0.5910     | 0.3863     | 0.6607   |
| Decision Tree           |  0.5952    | 0.2663     | 0.5842     | 0.3658     | 0.6241   |

### Best Model

**Logistic Regression** was selected as the best model based on ROC-AUC.

Performance:

* Accuracy: **60.49%**
* Precision: **28.14%**
* Recall: **62.90%**
* F1-Score: **38.88%**
* ROC-AUC: **0.6614**

The model achieved a recall of 62.90% for default cases, demonstrating its ability to identify a significant proportion of potentially high-risk applicants.

---

## Project Outputs

The project generates the following visualizations and result files:

* Default distribution
* Income distribution
* FICO score distribution
* Debt-to-income distribution
* Default rate by FICO score
* Model comparison chart
* Confusion matrix
* ROC curves
* Model comparison CSV
* Classification report

---

## Credit Risk Prediction

After training, the saved best-performing model can be used to predict the credit risk of a new applicant.

Run:

```bash
python src/predict.py
```

The prediction script returns:

* Credit-risk classification
* Default probability

Example:

```text
Prediction: HIGH CREDIT RISK
Likely to default.

Default Probability: 56.58%
```

---

## Project Structure

```text
CodeAlpha_Credit_Scoring/
│
├── data/
│   └── LC_loans_granting_model_dataset.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── best_credit_scoring_model.pkl
│
├── outputs/
│   ├── default_distribution.png
│   ├── income_distribution.png
│   ├── fico_distribution.png
│   ├── dti_distribution.png
│   ├── default_rate_by_fico.png
│   ├── model_comparison.png
│   ├── model_comparison.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── roc_curves.png
│
├── src/
│   └── predict.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Dataset Setup

Place the dataset inside:

```text
data/LC_loans_granting_model_dataset.csv
```

The large dataset is excluded from the GitHub repository using `.gitignore`.

---

## Run the Project

Execute:

```bash
python main.py
```

The program automatically:

1. Loads the dataset
2. Cleans the data
3. Creates financial features
4. Generates exploratory visualizations
5. Creates a stratified training sample
6. Splits the data into training and testing sets
7. Preprocesses numerical and categorical features
8. Trains three classification models
9. Evaluates model performance
10. Compares the models
11. Saves the trained models
12. Saves the best-performing model
13. Generates the confusion matrix and ROC curves

---

## Make a Prediction

After training:

```bash
python src/predict.py
```

The prediction script loads the saved best-performing model and predicts the credit risk of a new applicant.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

---

## Internship

This project was developed as part of the **CodeAlpha Machine Learning Internship - Task 1: Credit Scoring Model**.