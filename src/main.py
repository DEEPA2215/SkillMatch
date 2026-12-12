
import pandas as pd
import joblib

# Step 1: Load new trained model
saved_data = joblib.load("models/skillmatch_model_v2.pkl")

model = saved_data["model"]
skill_names = saved_data["skills"]

# Step 2: Required skills for each job role
job_skills = {
    "Data Analyst": [
        "python", "sql", "pandas", "numpy", "tableau"
    ],
    "Data Engineer": [
        "python", "sql", "airflow", "apache spark",
        "etl", "hadoop", "kafka"
    ],
    "Data Scientist": [
        "python", "sql", "pandas", "numpy",
        "machine learning", "deep learning"
    ],
    "ML Engineer": [
        "python", "machine learning", "deep learning",
        "tensorflow", "pytorch", "docker"
    ]
}

# Step 3: Get user skills
print("Enter your skills (1 = Yes, 0 = No)\n")

skills = {}

for skill in skill_names:
    value = int(input(skill + ": "))
    skills[skill] = value

# Step 4: Convert input into DataFrame
user_data = pd.DataFrame([skills])

# Step 5: Predict job role
prediction = model.predict(user_data)[0]

print("\nPredicted Job Role:", prediction)

# Step 6: Find missing skills
user_skills = [
    skill for skill, value in skills.items() if value == 1
]

required_skills = job_skills[prediction]

missing_skills = []

for skill in required_skills:
    if skill not in user_skills:
        missing_skills.append(skill)

print("\nYour Skills:", user_skills)
print("Required Skills:", required_skills)
print("Missing Skills:", missing_skills)
