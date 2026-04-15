# -------------------------------
# IMPORT LIBRARIES
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# LOAD DATASET
# -------------------------------
data = pd.read_csv("heart.csv")

print("Dataset Loaded Successfully!\n")
print(data.head())

# -------------------------------
# DATA VISUALIZATION
# -------------------------------

# 1. Target Count
sns.countplot(x='target', data=data)
plt.title("Heart Disease Count (0 = No, 1 = Yes)")
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()

# 3. Age Distribution
sns.histplot(data['age'], bins=20)
plt.title("Age Distribution")
plt.show()

# 4. Chest Pain vs Target
sns.countplot(x='cp', hue='target', data=data)
plt.title("Chest Pain vs Heart Disease")
plt.show()

# 5. Cholesterol vs Target
sns.boxplot(x='target', y='chol', data=data)
plt.title("Cholesterol vs Heart Disease")
plt.show()

# -------------------------------
# SPLIT DATA
# -------------------------------
X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# FEATURE SCALING
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# TRAIN MODEL
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# MODEL EVALUATION
# -------------------------------
y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# USER INPUT FOR PREDICTION
# -------------------------------
print("\n--- Enter Patient Details ---")

age = float(input("Age: "))
sex = float(input("Sex (1=Male, 0=Female): "))
cp = float(input("Chest Pain Type (0-3): "))
trestbps = float(input("Resting Blood Pressure: "))
chol = float(input("Cholesterol: "))
fbs = float(input("Fasting Blood Sugar (1/0): "))
restecg = float(input("Rest ECG (0-2): "))
thalach = float(input("Max Heart Rate: "))
exang = float(input("Exercise Angina (1/0): "))
oldpeak = float(input("Oldpeak: "))
slope = float(input("Slope (0-2): "))
ca = float(input("Number of Major Vessels (0-3): "))
thal = float(input("Thal (1-3): "))

input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                        restecg, thalach, exang, oldpeak,
                        slope, ca, thal]])

# Scale input
input_data = scaler.transform(input_data)

# Prediction
prediction = model.predict(input_data)

print("\n--- RESULT ---")
if prediction[0] == 1:
    print("⚠️ Heart Disease Detected")
else:
    print("✅ No Heart Disease")