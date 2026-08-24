import pandas as pd
from utils import load_model

# Load Saved Models
try:

    model = load_model()
    scaler = load_model(file_path="Scaler.pkl")
    ordinal_encoder = load_model(file_path="Ordinal_Encoder.pkl")
    freq_maps = load_model(file_path="Frequency_Encoder.pkl")
except FileNotFoundError:
    print("\nError: Model files not found. Please run train.py first.")

    exit()
# Allowed Categories
education_levels = [
    "High School",
    "Diploma",
    "Bachelor",
    "Master",
    "PhD"
]

company_sizes = [
    "Startup",
    "Small",
    "Medium",
    "Large",
    "Enterprise"
]

remote_options = [
    "Yes",
    "No",
    "Hybrid"
]

# Input Validation
def get_positive_int(message):
    while True:
        try:
            value = int(input(message))
            if value < 0:
                print("Value cannot be Negative...")
                continue
            return value
        except ValueError:
            print("Please Enter a Valid Integer...")

def get_choice(message, choices):
    while True:
        print("\nAvailable Options:")
        for i, item in enumerate(choices, start=1):
            print(f"{i}. {item}")
        value = input(message).strip().title()
        if value in choices:
            return value
        print("Invalid Choice...\n")

# Frequency Encoding
def frequency_encode(column, value):
    mapping = freq_maps[column]
    if value in mapping:
        return mapping[value]
    return 0

# Take User Input
def get_user_input():
    print("\n========== Salary Prediction ==========\n")
    user_data = {
        "job_title": input("Job Title : ").strip(),
        "experience_years": get_positive_int("Experience Years : "),
        "education_level": get_choice(
            "Education : ",
            education_levels
        ),
        "skills_count": get_positive_int("Skills Count : "),
        "industry": input("Industry : ").strip(),
        "company_size": get_choice(
            "Company Size : ",
            company_sizes
        ),
        "location": input("Location : ").strip(),
        "certifications": get_positive_int("Certifications : "),
        "remote_work": get_choice(
            "Remote Work : ",
            remote_options
        )
    }
    return user_data

# Data Preprocessing
def preprocess_input(user_data):
    ordinal_df = pd.DataFrame(
        [[
            user_data["education_level"],
            user_data["company_size"]
        ]],
        columns=[
            "education_level",
            "company_size"
        ]
    )
    ordinal_encoded = ordinal_encoder.transform(ordinal_df)
    education = ordinal_encoded[0][0]
    company = ordinal_encoded[0][1]
    job_title = frequency_encode(
        "job_title",
        user_data["job_title"]
    )
    industry = frequency_encode(
        "industry",
        user_data["industry"]
    )
    location = frequency_encode(
        "location",
        user_data["location"]
    )
    remote_yes = 1 if user_data["remote_work"] == "Yes" else 0
    remote_no = 1 if user_data["remote_work"] == "No" else 0
    remote_hybrid = 1 if user_data["remote_work"] == "Hybrid" else 0
    data = pd.DataFrame({
        "job_title": [job_title],
        "experience_years": [user_data["experience_years"]],
        "education_level": [education],
        "skills_count": [user_data["skills_count"]],
        "industry": [industry],
        "company_size": [company],
        "location": [location],
        "certifications": [user_data["certifications"]],
        "remote_work_Hybrid": [remote_hybrid],
        "remote_work_No": [remote_no],
        "remote_work_Yes": [remote_yes]

    })
    cols = [
        "experience_years",
        "skills_count",
        "certifications"
    ]
    data[cols] = scaler.transform(data[cols])
    return data

# Prediction Function
def predict_salary():
    user_data = get_user_input()
    processed_data = preprocess_input(user_data)
    salary = model.predict(processed_data)[0]
    return salary

# Testing
if __name__ == "__main__":
    salary = predict_salary()
    print(f"\nEstimated Salary : ${salary:.2f}")