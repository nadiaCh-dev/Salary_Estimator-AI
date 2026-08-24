# Salary Estimator AI

Salary Estimator AI is a beginner-friendly Machine Learning project that predicts an employee's estimated salary based on their professional and educational information.

The project compares multiple regression models and selects the best-performing model for salary prediction. A simple command-line interface is also provided so users can enter employee information and get a predicted salary.

## Features

* Data preprocessing and cleaning
* Exploratory Data Analysis
* Comparison of multiple regression models
* Cross-validation
* Automatic selection of the best model
* Saved trained model and preprocessing objects
* Command-line salary prediction system
* Input validation for user selections

## Machine Learning Models

The project compares the following regression models:

* Linear Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors (KNN)

Based on the current training results, Random Forest performs best with an R² score of approximately 96.72%.

The cross-validation mean score is approximately 96.66%.

## Dataset

The project uses `salary_dataset.csv`.

The model uses employee-related information such as:

* Job Title
* Experience Years
* Education
* Skills Count
* Industry
* Company Size
* Location
* Certifications
* Remote Work

The target variable is the employee's salary.

## Project Structure

```text
Salary_Estimator AI/
│
├── myenv/
├── salary_dataset.csv
├── train.py
├── predict.py
├── main.py
├── data_preprocessing.py
├── utils.py
│
├── exploratory_data_analysis.ipynb
├── visualize_results.ipynb
│
├── Best_Model.pkl
├── Frequency_Encoder.pkl
├── Ordinal_Encoder.pkl
├── Scaler.pkl
│
└── requirements.txt
```

## Model Training

Run:

```bash
python train.py
```

The training process:

1. Cleans and preprocesses the dataset.
2. Splits the data into training and testing sets.
3. Trains multiple regression models.
4. Compares their performance using MAE, MSE, RMSE, and R² Score.
5. Performs cross-validation.
6. Selects the best-performing model.
7. Saves the trained model and preprocessing objects.

Current training results:

| Model             | R² Score |
| ----------------- | -------: |
| Linear Regression |   0.6368 |
| Decision Tree     |   0.9294 |
| Random Forest     |   0.9672 |
| KNN               |   0.8882 |

Random Forest is currently selected as the best model.

## Running the Application

First install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Then run:

```bash
python main.py
```

The application provides two options:

```text
1. Predict Salary
2. Exit
```

When predicting a salary, the user provides information such as job title, experience, education, skills, industry, company size, location, certifications, and remote-work status.

The system then displays the estimated salary.

Example:

```text
==================================================
           EMPLOYEE SALARY PREDICTOR
==================================================
1. Predict Salary
2. Exit
==================================================
```

Example prediction:

```text
==================================================
Predicted Salary: 153182.9
==================================================
```

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Jupyter Notebook

## Requirements

Install the project dependencies using:

```bash
python -m pip install -r requirements.txt
```

This project was developed as a beginner-friendly Machine Learning project to practice regression, data preprocessing, model comparison, evaluation, and deployment through a simple command-line application.