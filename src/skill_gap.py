
# Required skills for each job role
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

# Get user skills
user_input = input("Enter your skills (comma separated): ")

# Convert input into lowercase list
user_skills = [
    skill.strip().lower()
    for skill in user_input.split(",")
]

# Get predicted job role
job_role = input("Enter predicted job role: ").strip()

if job_role in job_skills:

    required_skills = job_skills[job_role]

    missing_skills = []

    for skill in required_skills:
        if skill not in user_skills:
            missing_skills.append(skill)

    print("\nYour Skills:", user_skills)
    print("Predicted Job Role:", job_role)
    print("Required Skills:", required_skills)
    print("Missing Skills:", missing_skills)

else:
    print("Invalid Job Role!")
