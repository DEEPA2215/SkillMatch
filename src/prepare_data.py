
import pandas as pd
import ast
from sklearn.preprocessing import MultiLabelBinarizer

# Load dataset
data = pd.read_csv("data/skillmatch_training.csv")

# Convert skills into lists
data["Identified_Skills"] = data["Identified_Skills"].apply(ast.literal_eval)

# Convert skills into 0 and 1
mlb = MultiLabelBinarizer()
skill_features = mlb.fit_transform(data["Identified_Skills"])

# Input features
X = pd.DataFrame(skill_features, columns=mlb.classes_)

# Target output
y = data["Job_Role"]

# Display results
print("Total Job Records:", len(X))
print("Total Skill Features:", X.shape[1])
print("Total Job Roles:", y.nunique())

print("\nAvailable Skills:")
print(mlb.classes_.tolist())

print("\nJob Role Counts:")
print(y.value_counts())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))
from sklearn.tree import DecisionTreeClassifier

# Create model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

print("\nActual Job Roles:")
print(y_test.tolist())

print("\nPredicted Job Roles:")
print(y_pred)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predict test data
rf_pred = rf_model.predict(X_test)

# Evaluate model
print("\nRandom Forest Accuracy:")
print(accuracy_score(y_test, rf_pred))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred, zero_division=0))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nRandom Forest Cross Validation Scores:")
print(scores)

print("\nAverage Cross Validation Accuracy:")
print(scores.mean())
import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model and skill names together
joblib.dump(
    {
        "model": rf_model,
        "skills": mlb.classes_.tolist()
    },
    "models/skillmatch_model_v2.pkl"
)

print("\nRandom Forest Model Saved Successfully!")

# Check common skills for each job role

print("\nTop Skills for Each Job Role:")

for role in data["Job_Role"].unique():

    role_data = data[data["Job_Role"] == role]

    all_skills = []

    for skill_list in role_data["Identified_Skills"]:
        all_skills.extend(skill_list)

    skill_counts = pd.Series(all_skills).value_counts()

    print("\n", role)
    print(skill_counts.head(10))
