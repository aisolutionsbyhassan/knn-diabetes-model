## Diabetes Prediction with K-Nearest Neighbors

A machine-learning project using the **Pima Indians Diabetes dataset** to predict the likelihood of diabetes.

## 📊 Dataset
- Source: [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)  
- 768 records, 8 numeric features + target (`Outcome`).

## 🔄 Pre-processing
- Dropped **BloodPressure**, **SkinThickness**, and **Insulin** due to many invalid zeros.
- Outlier counts: Pregnancies 4, Glucose 5, BMI 19, DiabetesPedigreeFunction 29, Age 9.  
- Compared `StandardScaler` vs. `RobustScaler`; results were identical, so **no outliers were removed**.
- Final scaling: **StandardScaler**.

## 🧮 Model
- **Algorithm:** K-Nearest Neighbors (KNN)
- Hyperparameters tuned with grid search / cross-validation.

## ✅ Results
| Metric | Score |
|-------|------|
| Accuracy | **74 %** |
| Recall (diabetic class) | **84 %** |
| Precision (diabetic class) | 55 % |
| F1-score (diabetic class) | 66 % |

**Confusion Matrix**

[[72 30]


[ 7 36]]



