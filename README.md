# Ensemble Learning for Auction Price Prediction of Government Vehicles (DJKN)

<div align="center">
  <img src="https://img.shields.io/badge/Project-Ensemble%20Stacking%20Regression-0F172A?style=for-the-badge" alt="Project Badge">
  <img src="https://img.shields.io/badge/Dataset-DJKN%20Vehicle%20Auction-06B6D4?style=for-the-badge" alt="Dataset Badge">
  <img src="https://img.shields.io/badge/Models-RF%20%7C%20XGBoost%20%7C%20LightGBM%20%7C%20CatBoost%20%7C%20SVR-2563EB?style=for-the-badge" alt="Models Badge">
  <img src="https://img.shields.io/badge/Status-Completed-22C55E?style=for-the-badge" alt="Status Badge">
</div>

<p align="center">
  A machine learning project for predicting the <b>auction sale price</b> of government vehicles using <b>stacking ensemble regression</b> on DJKN auction transaction data.
</p>

---

## 📌 Project Overview

This project develops a **stacking ensemble regression model** to predict the sale price of government vehicle auctions managed through **DJKN** data. The goal is to improve price estimation quality by combining the strengths of multiple machine learning algorithms into a single meta-model.

The project is designed as a complete end-to-end machine learning workflow, covering:
- exploratory data analysis,
- preprocessing and feature engineering,
- training multiple base learners,
- stacking ensemble modeling,
- model evaluation,
- interpretability using feature importance and SHAP,
- and saving trained artifacts for future prediction use.

---

## 🎯 Business Problem

Auction price estimation is important for improving transparency, supporting decision making, and reducing subjectivity in public asset valuation.

In the context of government vehicle auctions, a reliable predictive model can help:
- estimate expected auction prices more consistently,
- identify factors that influence price outcomes,
- support analytical reporting,
- and provide a stronger data-driven foundation for asset-related decisions.

---

## 🧠 Objectives

- Build a machine learning model to predict vehicle auction sale prices
- Compare the performance of multiple regression algorithms
- Combine the best predictive signals using stacking ensemble learning
- Evaluate performance using business-relevant regression metrics
- Interpret model behavior using feature importance and SHAP values
- Create reusable artifacts for future inference on new vehicle data

---

## 🗂 Dataset

- **Dataset file:** [`Data_Lelang_Kendaraan_DJKN.xlsx`](./Data_Lelang_Kendaraan_DJKN.xlsx)
- **Notebook:** [`Ensemble_Stacking_DJKN_Final.ipynb`](./Ensemble_Stacking_DJKN_Final.ipynb)
- **Script:** [`ensemble_stacking_lelang_djkn.py`](./ensemble_stacking_lelang_djkn.py)
- **Domain:** Government vehicle auction transactions
- **Size:** approximately **27,893 transactions**
- **Coverage:** **72 KPKNL**, years **2022–2026**

Main variables include information such as:
- vehicle object type
- brand and type
- KPKNL location
- color
- manufacturing year
- auction year
- location category
- sale price

---

## ⚙️ Tools & Technologies

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **XGBoost**
- **LightGBM**
- **CatBoost**
- **SHAP**
- **Joblib**
- **Jupyter Notebook**

---

## 🧱 Modeling Approach

### Base Learners
This project uses five base learners with different strengths:
1. **Random Forest Regressor**
2. **XGBoost Regressor**
3. **LightGBM Regressor**
4. **CatBoost Regressor**
5. **Support Vector Regression (SVR)**

### Meta-Learner
- **Ridge Regression** is used as the final estimator in the stacking architecture.

### Why Stacking?
Stacking helps combine predictions from multiple algorithms so the final model can benefit from:
- tree-based robustness,
- boosting accuracy,
- categorical handling,
- and kernel-based non-linear modeling.

This diversity improves the chance of producing better generalization than relying on a single model.

---

## 🔍 Workflow

### 1. Exploratory Data Analysis (EDA)
- inspect dataset structure and missing values
- analyze distribution of auction prices
- explore brand, object type, year, and location patterns
- generate visual summaries for price behavior

### 2. Data Cleaning
- clean and convert `Harga Laku` into numeric format
- handle missing values, especially categorical fields such as color
- validate usable rows for modeling

### 3. Feature Engineering
The project creates additional features such as:
- `Umur_Kendaraan`
- `Kendaraan_Baru`
- `Log_Umur`

These engineered features help the model capture age-related price behavior more effectively.

### 4. Encoding & Transformation
- categorical variables are encoded using `LabelEncoder`
- target price is transformed using `log1p` to reduce skewness
- inverse transformation is applied during evaluation

### 5. Individual Model Training
Each base learner is trained and evaluated independently to establish baseline performance.

### 6. Stacking Ensemble Training
A `StackingRegressor` combines all five base learners using:
- **5-fold cross-validation**
- **Ridge Regression** as meta-learner

### 7. Evaluation & Interpretation
The final model is assessed using:
- **RMSE**
- **MAE**
- **MAPE**
- **R²**

Interpretability is supported using:
- built-in feature importance
- SHAP value analysis

---

## 📈 Evaluation Metrics

This project uses four main regression metrics:

- **RMSE** — penalizes larger prediction errors more strongly
- **MAE** — shows average absolute error in Rupiah
- **MAPE** — shows average percentage error
- **R² Score** — measures how well the model explains target variance

These metrics provide a practical balance between business interpretability and technical model quality.

---

## 🧪 Project Outputs

The script saves multiple artifacts in the `output_hasil/` folder, including:
- trained stacking model
- base learner model files
- label encoders
- feature list
- evaluation table
- EDA and comparison visualizations
- SHAP plots

---

## 📁 Repository Structure

```text
.
├── Data_Lelang_Kendaraan_DJKN.xlsx
├── Ensemble_Stacking_DJKN_Final.ipynb
├── Tesis_Ensemble_Stacking_DJKN.docx
├── ensemble_stacking_lelang_djkn.py
├── output_hasil/
├── catboost_info/
└── README.md
```

---

## ▶️ How to Run

### Option 1 — Run the Python script
```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost shap matplotlib seaborn openpyxl joblib
python ensemble_stacking_lelang_djkn.py
```

### Option 2 — Open the notebook
Use Jupyter Notebook or JupyterLab to explore:
- [`Ensemble_Stacking_DJKN_Final.ipynb`](./Ensemble_Stacking_DJKN_Final.ipynb)

---

## 📌 Analytical Highlights

- uses a **hybrid ensemble architecture** rather than a single algorithm
- includes **feature engineering** tailored to vehicle valuation context
- applies **log-transform** to stabilize target distribution
- compares multiple learners before final ensemble selection
- includes **SHAP analysis** for better interpretability
- saves reusable artifacts for deployment or further experimentation

---

## 🚀 Potential Improvements

Future improvements could include:
- adding a `requirements.txt` file for reproducibility
- building a Streamlit app for interactive prediction
- evaluating time-based validation strategies
- adding hyperparameter tuning logs and experiment tracking
- creating a deployment-ready API for auction price estimation
- improving handling of unseen categorical values for production use

---

## 👨‍💻 Author

**Ahmad Muzanni**  
Data Analyst | Machine Learning Enthusiast  
- GitHub: [Muzanni23](https://github.com/Muzanni23)
- LinkedIn: [ahmad-muzanni](https://www.linkedin.com/in/ahmad-muzanni/?skipRedirect=true)
- Email: [muzanni.uye@gmail.com](mailto:muzanni.uye@gmail.com)

---

## ⭐ Why This Project Matters

This repository demonstrates my ability to handle a real analytical case using advanced machine learning techniques, ensemble modeling, interpretability tools, and structured reporting. It is especially relevant for **Data Analyst**, **Machine Learning**, and **Data Science** portfolio presentation.
