import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def save_model(model, file_path='Best_Model.pkl'):
    joblib.dump(model, file_path)

def load_model(file_path='Best_Model.pkl'):
    return joblib.load(file_path)

def calculate_metrics(y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2score = r2_score(y_test, y_pred)
    return {'MAE':mae, 'MSE':mse, 'RMSE':rmse, 'R2Score':r2score}

def print_metrics(model_name, metrics):
    print(f"_______________ Model: {model_name} ________________")
    print(f"MAE: {metrics['MAE']:.2f}")
    print(f"MSE: {metrics['MSE']:.2f}")
    print(f"RMSE: {metrics['RMSE']:.2f}")
    print(f"R2Score: {metrics['R2Score']:.4f}")

def print_comparison_table(results):
    header = f"{'Model Name':<25}{'MAE':>12}{'MSE':>12}{'RMSE':>12}{'R2Score':>12}"
    print('\n' + '='*len(header))
    print(f"{'MODEL COMPARISON TABLE':^{len(header)}}")
    print('-'*len(header))
    print(header)
    print('-'*len(header))
    for model_name, metrics in results.items():
        row = (
            f"{model_name:<25}"
            f"{metrics['MAE']:>12.2}"
            f"{metrics['MSE']:>12.2}"
            f"{metrics['RMSE']:>12.2}"
            f"{metrics['R2Score']:>12.4}"
        )
        print(row)
    print('=' * len(header))
