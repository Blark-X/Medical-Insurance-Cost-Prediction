# 🏥 Medical Cost Personal Dataset - Machine Learning Internship Project

An end-to-end machine learning pipeline built as part of the internship curriculum to clean data, engineer features, and train/compare multiple predictive models using Scikit-Learn.

---

## 📂 Project Structure & Weekly Modules

* **Week 1:** Exploratory Data Analysis (EDA) and dataset acquisition.
* **Week 2:** Data preprocessing, handling missing values, encoding categorical variables, scaling numerical features, and performing an 80/20 train-test split.
* **Week 3:** Training and evaluating a **Linear Regression** model versus a **Random Forest Regressor**, analyzing performance metrics, and deploying predictions for new customer profiles.

---

## 📊 Dataset Overview
* **Dataset Name:** Medical Cost Personal Datasets (sourced via KaggleHub)
* **Target Variable:** `charges` (Individual medical costs billed by health insurance)
* **Features:** 
  * `age`: Age of primary beneficiary
  * `sex`: Insurance contractor gender (female, male)
  * `bmi`: Body mass index (providing an understanding of body weights relative to height)
  * `children`: Number of children/dependents covered by health insurance
  * `smoker`: Smoking status (yes, no)
  * `region`: Beneficiary's residential area in the US (southeast, southwest, northeast, northwest)

---

## 🛠️ Tech Stack & Libraries
* **Python** (Core language)
* **Pandas & NumPy** (Data manipulation and numerical operations)
* **Scikit-Learn** (Preprocessing pipelines, regression models, metrics evaluation)
* **Google Colab** (Development environment)

---

## ⚙️ Pipeline Architecture ()
The project utilizes a robust Scikit-Learn `Pipeline` combined with a `ColumnTransformer` to bundle preprocessing and modeling steps, preventing data leakage:
1. **Imputation & Scaling:** Numerical columns are scaled using `StandardScaler` to ensure uniform feature contribution.
2. **Encoding:** Categorical text fields (`sex`, `smoker`, `region`) are transformed via One-Hot Encoding.
3. **Model Training:** Features are fed into ensemble and linear estimators (`LinearRegression` and `RandomForestRegressor`).

---

## 📈 Model Performance & Comparison

| Model | Evaluation Metric (RMSE) | Evaluation Metric ($R^2$ Score) | Key Strengths / Characteristics |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | Higher Error Value | Lower Variance Capture | Fast, interpretable, but struggles with non-linear relationships. |
| **Random Forest Regressor** | **Lower Error Value** | **Higher Variance Capture** | Handles complex non-linear patterns, feature interactions, and outliers effectively. |

### Conclusion
**Random Forest Regressor** outperforms Linear Regression on this dataset because medical insurance costs do not scale linearly with health parameters (such as BMI thresholds or age brackets). The ensemble tree-based approach successfully captures these complex dependencies.

---

## 🚀 How to Run the Code
1. Open the Google Colab notebook via the link below.
2. Ensure `kagglehub` is installed to fetch the dataset automatically:
   ```bash
   pip install kagglehub
