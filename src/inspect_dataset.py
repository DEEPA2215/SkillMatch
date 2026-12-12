
import pandas as pd

data = pd.read_csv("data/ai_ml_jobs_final.csv")

def categorize_role(title):
    title = title.lower()

    if "data engineer" in title:
        return "Data Engineer"

    elif "machine learning engineer" in title or "ml engineer" in title:
        return "ML Engineer"

    elif "data scientist" in title:
        return "Data Scientist"

    elif "data analyst" in title:
        return "Data Analyst"

    else:
        return "Other"

data["Job_Role"] = data["Title"].apply(categorize_role)

data = data[data["Job_Role"] != "Other"]

data.to_csv("data/skillmatch_training.csv", index=False)

print("Training Dataset Shape:", data.shape)

print("\nJob Role Distribution:")
print(data["Job_Role"].value_counts())

print("\nTraining dataset saved!")
