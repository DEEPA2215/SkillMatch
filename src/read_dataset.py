
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load dataset
data = pd.read_csv("data/job_roles_v2.csv")

print("\nDATASET")
print(data)

# Step 2: Dataset analysis
print("\nDataset Shape:", data.shape)
print("\nMissing Values:")
print(data.isnull().sum())

# Step 3: Separate Features and Target
X = data.drop("Job_Role", axis=1)
y = data["Job_Role"]

print("\nInput Features:")
print(X)

print("\nTarget:")
print(y)

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Step 5: Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDECISION TREE")
print("Accuracy:", dt_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, dt_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

# Step 6: Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRANDOM FOREST")
print("Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

# Step 7: Compare models
print("\nMODEL COMPARISON")
print("Decision Tree Accuracy:", dt_accuracy)
print("Random Forest Accuracy:", rf_accuracy)

# Step 8: Save Random Forest model
joblib.dump(rf_model, "models/skillmatch_model.pkl")

print("\nModel saved successfully!")
