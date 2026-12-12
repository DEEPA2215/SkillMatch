
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="SkillMatch",
    page_icon="🎯",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

h1 {
    color: #2563eb;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 18px;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}

.result-box {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dbeafe;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)

# Load ML model
saved_data = joblib.load("models/skillmatch_model_v2.pkl")

model = saved_data["model"]
all_skills = saved_data["skills"]

# Required skills for each job role
job_skills = {
    "Data Analyst": [
        "python", "sql", "pandas", "numpy",
        "tableau", "mysql", "postgresql"
    ],

    "Data Engineer": [
        "python", "sql", "pandas", "etl",
        "airflow", "apache spark", "pyspark",
        "hadoop", "kafka", "aws", "docker"
    ],

    "Data Scientist": [
        "python", "sql", "pandas", "numpy",
        "machine learning", "deep learning",
        "pytorch", "tensorflow"
    ],

    "ML Engineer": [
        "python", "sql", "machine learning",
        "deep learning", "pytorch", "tensorflow",
        "docker", "git", "aws"
    ]
}

# Learning suggestions
learning_resources = {
    "airflow": "Learn workflow automation using Apache Airflow.",
    "apache spark": "Learn big data processing using Apache Spark.",
    "aws": "Learn cloud computing using AWS.",
    "azure": "Learn cloud services using Microsoft Azure.",
    "deep learning": "Learn neural networks and deep learning.",
    "docker": "Learn application containerization using Docker.",
    "etl": "Learn Extract, Transform and Load processes.",
    "gcp": "Learn Google Cloud Platform.",
    "git": "Practice version control using Git.",
    "hadoop": "Learn big data processing using Hadoop.",
    "kafka": "Learn real-time data streaming using Kafka.",
    "machine learning": "Learn ML algorithms and model training.",
    "mysql": "Practice database management using MySQL.",
    "nosql": "Learn NoSQL database concepts.",
    "numpy": "Learn numerical computing using NumPy.",
    "pandas": "Learn data analysis using Pandas.",
    "postgresql": "Practice database operations using PostgreSQL.",
    "pyspark": "Learn big data processing using PySpark.",
    "python": "Practice Python programming.",
    "pytorch": "Learn deep learning using PyTorch.",
    "spark ml": "Learn machine learning using Spark ML.",
    "sql": "Practice SQL queries and database operations.",
    "tableau": "Learn data visualization using Tableau.",
    "tensorflow": "Learn neural networks using TensorFlow."
}

# Application heading
st.title("🎯 SkillMatch")

st.markdown(
    '<p class="subtitle">ML-Based Job Role Prediction & Skill Gap Analyzer</p>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.subheader("👋 Welcome to SkillMatch")

st.write(
    "Discover the job role that matches your technical skills. "
    "Select the skills you know and let our Machine Learning model "
    "predict your suitable career role."
)

st.info("Select your current technical skills below.")

# Skill selection
st.subheader("💻 Select Your Technical Skills")

selected_skills = []

col1, col2, col3 = st.columns(3)

for i, skill in enumerate(all_skills):

    with [col1, col2, col3][i % 3]:

        if st.checkbox(skill.title(), key=skill):
            selected_skills.append(skill)

st.write(f"**Selected Skills: {len(selected_skills)} / {len(all_skills)}**")

st.divider()

# Predict button
if st.button("🚀 Predict My Job Role"):

    if len(selected_skills) == 0:

        st.warning("Please select at least one skill.")

    else:

        # Convert skills into 0 and 1
        user_data = pd.DataFrame([{
            skill: 1 if skill in selected_skills else 0
            for skill in all_skills
        }])

        # Ensure correct feature order
        user_data = user_data[all_skills]

        # Predict job role
        prediction = model.predict(user_data)[0]

        st.divider()

        st.subheader("🎯 Your Predicted Job Role")

        st.success(f"Your Suitable Job Role: {prediction}")

        # Skill gap analysis
        required_skills = job_skills[prediction]

        missing_skills = []

        for skill in required_skills:

            if skill not in selected_skills:
                missing_skills.append(skill)

        matched_skills = len(required_skills) - len(missing_skills)

        # Match percentage
        match_percentage = (
            matched_skills / len(required_skills)
        ) * 100

        # Result metrics
        st.subheader("📊 Your Skill Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric("Selected Skills", len(selected_skills))

        c2.metric("Matched Skills", matched_skills)

        c3.metric("Missing Skills", len(missing_skills))

        st.divider()

        # Match percentage
        st.subheader("📈 Skill Match Percentage")

        st.progress(match_percentage / 100)

        st.write(f"**Your Skill Match: {match_percentage:.1f}%**")

        st.divider()

        # Required skills
        st.subheader("✅ Required Skills")

        st.write(", ".join(skill.title() for skill in required_skills))

        # Missing skills
        st.subheader("❌ Missing Skills")

        if len(missing_skills) == 0:

            st.success("Excellent! You have all the skills in this role's skill map.")

        else:

            for skill in missing_skills:

                st.write("🔹", skill.title())

        st.divider()

        # Learning recommendations
        st.subheader("📚 Recommended Learning Path")

        if len(missing_skills) == 0:

            st.success("You are ready to explore this job role!")

        else:

            for skill in missing_skills:

                with st.expander(f"Learn {skill.title()}"):

                    st.write(learning_resources.get(
                        skill,
                        "Practice this skill using projects and tutorials."
                    ))

# Footer
st.divider()

st.markdown(
    "<p style='text-align:center;color:gray;'>"
    "SkillMatch | Machine Learning Based Career Guidance System"
    "</p>",
    unsafe_allow_html=True
)
