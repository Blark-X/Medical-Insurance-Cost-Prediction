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

   ## Week 4: Model Optimization and Feature Importance

In Week 4, the Medical Insurance Cost Prediction project was further improved by applying hyperparameter tuning and feature engineering techniques. GridSearchCV with 5-fold cross-validation was used to evaluate 24 different Random Forest configurations and identify the best hyperparameters. The optimized Random Forest model achieved an MAE of **2479.29**, RMSE of **4432.44**, and R² score of **0.8931**, improving upon the original Random Forest model. Additionally, a new `bmi_category` feature was created to classify individuals into Underweight, Normal, Overweight, and Obese categories. Feature importance analysis revealed that smoking status, BMI, and age were the most influential predictors of insurance charges. Although feature engineering did not improve the tuned model's performance further, the optimized Random Forest was selected as the final model.

### Week 4 Techniques
- Hyperparameter Tuning using GridSearchCV.
- 5-Fold Cross-Validation.
- Feature Engineering using BMI Categories.
- Feature Importance Analysis.
- Model Evaluation using MAE, RMSE, and R².

### Final Model Performance

| Metric | Original Random Forest | Tuned Random Forest |
|---|---:|---:|
| MAE | 2586.37 | **2479.29** |
| RMSE | 4678.88 | **4432.44** |
| R² Score | 0.8809 | **0.8931** |

### Key Learning Outcomes
- Understood how hyperparameter tuning improves model performance.
- Learned to use cross-validation for model selection.
- Applied feature engineering to create meaningful input variables.
- Analyzed feature importance to understand model predictions.
- Compared baseline, tuned, and feature-engineered models.
