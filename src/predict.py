
import pandas as pd
import joblib

# Step 1: Load new trained model
saved_data = joblib.load("models/skillmatch_model_v2.pkl")

model = saved_data["model"]
skill_names = saved_data["skills"]

# Step 2: Get user skills
skills = {}

print("Enter your skills (1 = Yes, 0 = No)\n")

for skill in skill_names:
    value = int(input(skill + ": "))
    skills[skill] = value

# Step 3: Convert input into DataFrame
user_data = pd.DataFrame([skills])

# Step 4: Predict job role
prediction = model.predict(user_data)

print("\nYour Predicted Job Role:", prediction[0])
