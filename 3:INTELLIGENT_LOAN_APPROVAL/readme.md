# Loan Approval Classification — Practice Implementation

A hands-on machine learning exercise focused on data preprocessing, feature engineering, and model evaluation using Python and Scikit-Learn on a Loan Approval dataset.

## 📌 Overview

The objective of this practice script is to translate classification algorithm theory into code by implementing an end-to-end binary classification workflow:

1. **Data Cleaning & Preprocessing**:
   - Dropped non-informative columns (`Applicant_ID`).
   - Handled missing categorical data using `SimpleImputer` (most frequent value).
   - Imputed numerical attributes using `SimpleImputer` (mean strategy).
2. **Feature Encoding & Scaling**:
   - Encoded ordinal variables (`Education_Level`, `Loan_Approved`) using `LabelEncoder`.
   - Encoded nominal categorical variables using `OneHotEncoder` (with `drop="first"`).
   - Standardized feature matrices using `StandardScaler`.
3. **Feature Engineering**:
   - Created a non-linear feature transformation (`Credit_Score_SQ`) to analyze changes in model performance.
4. **Model Benchmarking**:
   - Trained and compared **Logistic Regression**, **k-Nearest Neighbors (kNN)**, and **Gaussian Naive Bayes**.
   - Evaluated models using **Accuracy**, **Precision**, **Recall**, and **Confusion Matrices** before and after feature engineering.

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`train_test_split`, `SimpleImputer`, `OneHotEncoder`, `LabelEncoder`, `StandardScaler`, `LogisticRegression`, `KNeighborsClassifier`, `GaussianNB`, `metrics`)
