
import pandas as pd

# Step 1: Load dataset
data = pd.read_csv("data/job_roles_v2.csv")

print("ORIGINAL DATASET")
print("Dataset Shape:", data.shape)

# Step 2: Display job role distribution
print("\nJob Role Distribution:")
print(data["Job_Role"].value_counts())

# Step 3: Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Step 4: Check duplicate rows
print("\nDuplicate Rows:", data.duplicated().sum())

# Step 5: Display available job roles
print("\nAvailable Job Roles:")
print(data["Job_Role"].unique())

# Step 6: Display available skills
print("\nAvailable Skills:")
print(data.drop("Job_Role", axis=1).columns.tolist())

# Step 7: Remove duplicate rows
data = data.drop_duplicates()

# Step 8: Display cleaned dataset
print("\nAFTER REMOVING DUPLICATES")

print("New Dataset Shape:", data.shape)

print("\nNew Job Role Distribution:")
print(data["Job_Role"].value_counts())

# Step 9: Save cleaned dataset
data.to_csv("data/job_roles_v2.csv", index=False)

print("\nCleaned dataset saved successfully!")
