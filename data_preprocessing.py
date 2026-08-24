# importing libraries
import pandas as pd
from utils import save_model
from sklearn.preprocessing import OrdinalEncoder

# data preprocessing functions
def loading_dataset(file_path = 'salary_dataset.csv'):
    return pd.read_csv(file_path)

def missing_data_handling(data):
    for col in data.columns:
        if data[col].isnull().sum() > 0:
            if data[col].dtype in ['int64', 'float64']:
                data[col] = data[col].fillna(data[col].median())
            else:
                data[col] = data[col].fillna(data[col].mode()[0])
    return data

def remove_duplicate_rows(data):
        return data.drop_duplicates()

def outlier_removal(data):
    data = data.copy()
    for col in data.select_dtypes(include='number').columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3-Q1
        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR
        data = data[(data[col]>=lower_limit) & (data[col]<=upper_limit)]
    return data

def encoding_categorical_features(data):
    # ordinal encoding
    ordinal_cols = ['education_level', 'company_size']
    ordinal_order = [
        ['High School', 'Diploma', 'Bachelor', 'Master', 'PhD'],
        ['Startup', 'Small', 'Medium', 'Large', 'Enterprise']
    ]
    oe = OrdinalEncoder(categories=ordinal_order)
    data[ordinal_cols] = oe.fit_transform(data[ordinal_cols])
    save_model(oe, file_path='Ordinal_Encoder.pkl')

    # onehot encoding
    data = pd.get_dummies(data, columns=['remote_work'])
  
    # frequency encoding
    freq_maps = {}
    for col in ['job_title', 'industry', 'location']:
        freq = data[col].value_counts()
        # save mapping
        freq_maps[col] = freq.to_dict()
        # encode
        data[col] = data[col].map(freq)
        save_model(freq_maps, file_path='Frequency_Encoder.pkl')

    return data

def clean_data(data):
    print('Cleaning Data .....')
    data = missing_data_handling(data)
    data = remove_duplicate_rows(data)
    data = outlier_removal(data)
    data = encoding_categorical_features(data)
    return data

def split_features_and_target(data):
    print("Splitting Features and Target.....")
    X = data.drop(columns=['salary'])
    y = data['salary']
    feature_names = list(X.columns)
    return X, y, feature_names
