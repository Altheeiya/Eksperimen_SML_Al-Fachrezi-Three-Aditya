import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os
import argparse


def load_data(url: str) -> pd.DataFrame:
    df = pd.read_csv(url)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)
    return df_clean


def remove_unnecessary_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    df_reduced = df.drop(columns=columns, axis=1)
    return df_reduced


def encode_categorical_features(df: pd.DataFrame) -> tuple:
    df_encoded = df.copy()
    categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le
    
    return df_encoded, label_encoders


def split_features_target(df: pd.DataFrame, target_col: str) -> tuple:
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def scale_numerical_features(X_train: pd.DataFrame, X_test: pd.DataFrame, numerical_cols: list) -> tuple:
    scaler = StandardScaler()
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    return X_train_scaled, X_test_scaled, scaler


def save_preprocessed_data(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                           y_train: pd.Series, y_test: pd.Series, 
                           output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    
    X_train.to_csv(f'{output_dir}/X_train.csv', index=False)
    X_test.to_csv(f'{output_dir}/X_test.csv', index=False)
    y_train.to_csv(f'{output_dir}/y_train.csv', index=False)
    y_test.to_csv(f'{output_dir}/y_test.csv', index=False)


def run_preprocessing_pipeline(url: str, output_dir: str) -> dict:
    print("=" * 60)
    print("AUTOMATED PREPROCESSING PIPELINE")
    print("=" * 60)
    
    print("\n[1/7] Loading data...")
    df = load_data(url)
    print(f"      Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n[2/7] Handling missing values...")
    df = handle_missing_values(df)
    print("      Missing values handled")
    
    print("\n[3/7] Removing unnecessary columns...")
    df = remove_unnecessary_columns(df, ['customerID'])
    print(f"      Columns remaining: {df.shape[1]}")
    
    print("\n[4/7] Encoding categorical features...")
    df, label_encoders = encode_categorical_features(df)
    print(f"      Encoded {len(label_encoders)} categorical columns")
    
    print("\n[5/7] Splitting features and target...")
    X, y = split_features_target(df, 'Churn')
    print(f"      Features shape: {X.shape}, Target shape: {y.shape}")
    
    print("\n[6/7] Splitting train and test sets...")
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    print(f"      Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    print("\n[7/7] Scaling numerical features...")
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X_train_scaled, X_test_scaled, scaler = scale_numerical_features(X_train, X_test, numerical_cols)
    print("      Scaling completed")
    
    print(f"\n[SAVE] Saving preprocessed data to '{output_dir}/'...")
    save_preprocessed_data(X_train_scaled, X_test_scaled, y_train, y_test, output_dir)
    print("      Data saved successfully!")
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED!")
    print("=" * 60)
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'label_encoders': label_encoders,
        'scaler': scaler
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Automated Preprocessing Pipeline for Telco Churn')
    parser.add_argument('--url', type=str, 
                        default='https://drive.google.com/uc?id=1NAsiuJB2_o1cV05gCE9siiR_lj_i_2nP',
                        help='URL to the dataset')
    parser.add_argument('--output', type=str, 
                        default='telco_churn_preprocessing',
                        help='Output directory for preprocessed data')
    
    args = parser.parse_args()
    
    result = run_preprocessing_pipeline(args.url, args.output)
