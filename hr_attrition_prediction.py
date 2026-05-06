# ==========================================================
# HR EMPLOYEE ATTRITION PREDICTION
# MACHINE LEARNING + EDA CASE STUDY PROJECT
# ==========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# ==========================================================
# DISPLAY DATASET
# ==========================================================

print("\n==============================")
print("FIRST 5 ROWS OF DATASET")
print("==============================\n")

print(df.head())

# ==========================================================
# DATASET INFORMATION
# ==========================================================

print("\n==============================")
print("DATASET INFORMATION")
print("==============================\n")

print(df.info())

print("\n==============================")
print("DATASET SHAPE")
print("==============================\n")

print(df.shape)

print("\n==============================")
print("MISSING VALUES")
print("==============================\n")

print(df.isnull().sum())

# ==========================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

print("\n==============================")
print("STATISTICAL SUMMARY")
print("==============================\n")

print(df.describe())

# ==========================================================
# ATTRITION DISTRIBUTION
# ==========================================================

plt.figure(figsize=(6,5))

df['Attrition'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Attrition Distribution")

plt.ylabel("")

plt.show()

# ==========================================================
# GENDER DISTRIBUTION
# ==========================================================

plt.figure(figsize=(6,5))

df['Gender'].value_counts().plot(
    kind='bar'
)

plt.title("Gender Distribution")

plt.xlabel("Gender")

plt.ylabel("Count")

plt.show()

# ==========================================================
# DEPARTMENT DISTRIBUTION
# ==========================================================

plt.figure(figsize=(8,5))

df['Department'].value_counts().plot(
    kind='bar'
)

plt.title("Department Distribution")

plt.xlabel("Department")

plt.ylabel("Employees")

plt.show()

# ==========================================================
# JOB SATISFACTION DISTRIBUTION
# ==========================================================

plt.figure(figsize=(6,5))

plt.hist(df['JobSatisfaction'], bins=4)

plt.title("Job Satisfaction Distribution")

plt.xlabel("Job Satisfaction")

plt.ylabel("Frequency")

plt.show()

# ==========================================================
# AGE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df['Age'], bins=15)

plt.title("Employee Age Distribution")

plt.xlabel("Age")

plt.ylabel("Frequency")

plt.show()

# ==========================================================
# MONTHLY INCOME DISTRIBUTION
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df['MonthlyIncome'], bins=20)

plt.title("Monthly Income Distribution")

plt.xlabel("Monthly Income")

plt.ylabel("Frequency")

plt.show()

# ==========================================================
# MONTHLY INCOME VS ATTRITION
# ==========================================================

plt.figure(figsize=(8,5))

attrition_yes = df[df['Attrition'] == 'Yes']['MonthlyIncome']

attrition_no = df[df['Attrition'] == 'No']['MonthlyIncome']

plt.hist(attrition_yes, alpha=0.7, label='Yes')

plt.hist(attrition_no, alpha=0.7, label='No')

plt.title("Monthly Income vs Attrition")

plt.xlabel("Monthly Income")

plt.ylabel("Frequency")

plt.legend()

plt.show()

# ==========================================================
# OVERTIME VS ATTRITION
# ==========================================================

overtime_attrition = pd.crosstab(
    df['OverTime'],
    df['Attrition']
)

print("\n==============================")
print("OVERTIME VS ATTRITION")
print("==============================\n")

print(overtime_attrition)

# ==========================================================
# MARITAL STATUS DISTRIBUTION
# ==========================================================

plt.figure(figsize=(7,5))

df['MaritalStatus'].value_counts().plot(
    kind='bar'
)

plt.title("Marital Status Distribution")

plt.xlabel("Marital Status")

plt.ylabel("Count")

plt.show()

# ==========================================================
# EDUCATION FIELD DISTRIBUTION
# ==========================================================

plt.figure(figsize=(10,5))

df['EducationField'].value_counts().plot(
    kind='bar'
)

plt.title("Education Field Distribution")

plt.xlabel("Education Field")

plt.ylabel("Count")

plt.show()

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

# Create Tenure in Months Feature
df['Tenure_Months'] = df['YearsAtCompany'] * 12

# Create Promotion Stagnation Feature
df['Promotion_Stagnation'] = np.where(
    df['YearsSinceLastPromotion'] > 3,
    1,
    0
)

print("\n==============================")
print("NEW FEATURES CREATED")
print("==============================\n")

print(df[['YearsAtCompany',
          'Tenure_Months',
          'YearsSinceLastPromotion',
          'Promotion_Stagnation']].head())

# ==========================================================
# ATTRITION COUNT
# ==========================================================

print("\n==============================")
print("ATTRITION COUNT")
print("==============================\n")

print(df['Attrition'].value_counts())

# ==========================================================
# DATA PREPROCESSING
# ==========================================================

label_encoder = LabelEncoder()

for column in df.columns:

    if df[column].dtype == 'object':

        df[column] = label_encoder.fit_transform(df[column])

# ==========================================================
# DEFINE FEATURES & TARGET
# ==========================================================

X = df.drop('Attrition', axis=1)

y = df['Attrition']

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================================
# MODEL BUILDING
# ==========================================================

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

# ==========================================================
# PREDICTION
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# MODEL EVALUATION
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL ACCURACY")
print("==============================\n")

print("Accuracy :", accuracy)

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================\n")

print(confusion_matrix(y_test, y_pred))

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================\n")

print(classification_report(y_test, y_pred))

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({

    'Feature': X.columns,
    'Coefficient': model.coef_[0]

})

importance = importance.sort_values(
    by='Coefficient',
    ascending=False
)

print("\n==============================")
print("TOP IMPORTANT FEATURES")
print("==============================\n")

print(importance.head(10))

# ==========================================================
# SAVE FINAL OUTPUT
# ==========================================================

df.to_csv(
    "HR_Attrition_Final_Output.csv",
    index=False
)

print("\n==============================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("==============================")