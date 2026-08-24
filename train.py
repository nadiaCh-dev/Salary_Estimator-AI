# importing modules
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from data_preprocessing import loading_dataset, clean_data, split_features_and_target
from utils import save_model, calculate_metrics, print_comparison_table

def get_models():
    models = {
        'LinearRegression' : LinearRegression(),
        'DecisionTree' : DecisionTreeRegressor(random_state=42),
        'RandomForest' : RandomForestRegressor(random_state=42, n_estimators=20, n_jobs=-1),
        'KNN' : KNeighborsRegressor(n_neighbors=2)
    }
    return models

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    models = get_models()
    trained_models = {}
    results = {}
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        trained_models[model_name] = model
        results[model_name] = metrics
    return trained_models, results

def select_best_model(trained_models, results):
    best_model_name = max(results, key=lambda name: results[name]['R2Score'])
    best_model = trained_models[best_model_name]
    return best_model_name, best_model
    
def main():
    print('\n' + '='*50)
    print('        SALARY ESTIMATOR AI - MODEL TRAINING')
    print('='*50)

    # Step1: Load and Clean Data
    original_data = loading_dataset()
    cleaned_data = clean_data(original_data)

    # Step2: Separate X/y
    X, y, feature_names = split_features_and_target(cleaned_data)

    # Step3: Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

    # Step4: Scale Testing and Training Features
    scaler = StandardScaler()
    cols = ['experience_years', 'skills_count', 'certifications']
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])
    save_model(scaler, 'Scaler.pkl')

    print(f"\nTraining Data Samples: {X_train.shape[0]}")
    print(f"Testing Data Samples: {X_test.shape[0]}")

    # Step5: Training multiple Models and Evaluate them
    trained_models, results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    print_comparison_table(results)

    # Step6: Select Best Model
    best_model_name, best_model = select_best_model(trained_models, results)
    print('\nBest Model Selected: ', best_model_name)
    print(f"Best Model Scores: {round(results[best_model_name]['R2Score']*100, 2)}%")

    # Step7: Cross Validation
    score = cross_val_score(best_model, X, y, cv=5)
    print(f"\nCross Validation Score: {score}")
    print(f"CV Mean: {score.mean()}")

    # Step7: Save Best Model
    save_model(best_model, file_path='Best_Model.pkl')

    print("\nTraining Completed....")
    print("Best Model Selected....")
    print("Model Saved Successfully....")

if __name__ == '__main__':
    main()