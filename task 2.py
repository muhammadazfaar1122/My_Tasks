# Credit Risk Prediction - Complete Code

# 1. Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 2. Load Dataset
df = pd.read_csv('Loan_Data.csv')  # Change to your file name
print("Initial Data Preview:")
print(df.head())

# 3. Handle Missing Data
print("\nMissing Values Before Handling:")
print(df.isnull().sum())

# Fill categorical with mode, numerical with median
cat_cols = df.select_dtypes(include='object').columns
num_cols = df.select_dtypes(include='number').columns

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# 4. Encode Categorical Variables
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# 5. Visualize Key Features
plt.figure(figsize=(12, 4))

# Loan Amount Distribution
plt.subplot(1, 3, 1)
sns.histplot(df['LoanAmount'], kde=True)
plt.title("Loan Amount Distribution")

# Education Count
plt.subplot(1, 3, 2)
sns.countplot(x='Education', data=df)
plt.title("Education Levels")

# Applicant Income Distribution
plt.subplot(1, 3, 3)
sns.histplot(df['ApplicantIncome'], kde=True)
plt.title("Applicant Income Distribution")

plt.tight_layout()
plt.show()

# 6. Prepare Data for Training
X = df.drop(columns=['Loan_Status'])  # Features
y = df['Loan_Status']                 # Target

# Split dataset into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Train Models

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# Decision Tree
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

# 8. Evaluate Models

# Logistic Regression Evaluation
print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_lr)
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# Decision Tree Evaluation
print("\n--- Decision Tree ---")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_dt)
plt.title("Decision Tree Confusion Matrix")
plt.show()

# 9. Summary Report
print("\n--- Model Comparison ---")
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
