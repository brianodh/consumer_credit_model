"""
Data Preprocessing Module for Consumer Credit Default Prediction

This module contains the CreditDataPreprocessor class which handles:
- Feature identification (numeric vs categorical)
- Missing value imputation
- One-hot encoding
- Feature scaling
- SMOTE for class imbalance
- RFECV for feature selection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')


class CreditDataPreprocessor:
    """
    Complete preprocessing pipeline for Home Credit dataset
    
    This class handles the entire preprocessing workflow including:
    1. Data cleaning (outlier handling, feature engineering)
    2. Feature type identification
    3. Creating sklearn pipelines for numeric and categorical features
    4. SMOTE for handling class imbalance
    5. RFECV for feature selection
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the preprocessor
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.numeric_features = None
        self.categorical_features = None
        self.preprocessor = None
        self.selected_features = None
        self.feature_names_after_encoding = None
        
    def identify_feature_types(self, df):
        """
        Identify numeric and categorical features in the dataset
        
        Args:
            df (DataFrame): Input dataframe
            
        Returns:
            tuple: (numeric_features, categorical_features)
        """
        # Exclude target and ID columns
        exclude_cols = ['TARGET', 'SK_ID_CURR']
        
        # Identify numeric features
        self.numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.numeric_features = [f for f in self.numeric_features if f not in exclude_cols]
        
        # Identify categorical features
        self.categorical_features = df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"Numeric features: {len(self.numeric_features)}")
        print(f"Categorical features: {len(self.categorical_features)}")
        
        return self.numeric_features, self.categorical_features
    
    def create_preprocessor(self, numeric_features, categorical_features):
        """
        Create sklearn preprocessing pipeline
        
        Args:
            numeric_features (list): Names of numeric features
            categorical_features (list): Names of categorical features
            
        Returns:
            ColumnTransformer: Preprocessing pipeline
        """
        # Numeric preprocessing: impute median, then scale
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical preprocessing: impute with 'missing', then one-hot encode
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine preprocessors
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        return self.preprocessor
    
    def clean_data(self, df):
        """
        Clean the dataset before preprocessing
        
        Handles:
        - DAYS_EMPLOYED outliers (365243 represents unemployed)
        - Division by zero protection for CREDIT_TERM
        - Creates new features: credit_to_income_ratio, annuity_to_income_ratio, 
          credit_term, age_years, employment_years
        
        Args:
            df (DataFrame): Input dataframe
            
        Returns:
            DataFrame: Cleaned dataframe
        """
        df = df.copy()
        
        # Convert DAYS_EMPLOYED outliers (365243 represents unemployed)
        df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
        
        # Create new features
        df['CREDIT_TO_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
        df['ANNUITY_TO_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
        
        # CREDIT_TERM: Protect against division by zero and infinite values
        # Credit term in months = annuity / (credit_amount / 12)
        # If credit_amount is zero, this would be problematic
        df['CREDIT_TERM'] = df['AMT_ANNUITY'] / (df['AMT_CREDIT'] / 12)
        # Replace infinite values with NaN (will be imputed later)
        df['CREDIT_TERM'] = df['CREDIT_TERM'].replace([np.inf, -np.inf], np.nan)
        
        # Age in years (DAYS_BIRTH is negative)
        df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
        
        # Employment length in years
        df['EMPLOYMENT_YEARS'] = -df['DAYS_EMPLOYED'] / 365
        # Replace infinite values with NaN
        df['EMPLOYMENT_YEARS'] = df['EMPLOYMENT_YEARS'].replace([np.inf, -np.inf], np.nan)
        
        return df
    
    def select_features(self, X, y):
        """
        Select top features using Recursive Feature Elimination with Cross-Validation
        
        Args:
            X (DataFrame): Feature matrix
            y (Series): Target variable
            
        Returns:
            tuple: (X_selected, selector)
        """
        print("Starting feature selection...")
        
        # Use Random Forest for feature selection
        estimator = RandomForestClassifier(
            n_estimators=100, 
            random_state=self.random_state,
            n_jobs=-1
        )
        
        selector = RFECV(
            estimator, 
            step=5, 
            cv=3, 
            scoring='roc_auc', 
            n_jobs=-1
        )
        selector.fit(X, y)
        
        # Get selected features
        self.selected_features = X.columns[selector.support_].tolist()
        print(f"Selected {len(self.selected_features)} features out of {X.shape[1]}")
        
        return X[self.selected_features], selector
    
    def apply_smote(self, X, y):
        """
        Apply SMOTE (Synthetic Minority Over-sampling Technique) for class imbalance
        
        Args:
            X (DataFrame): Feature matrix
            y (Series): Target variable
            
        Returns:
            tuple: (X_resampled, y_resampled)
        """
        print(f"Original class distribution: {pd.Series(y).value_counts().to_dict()}")
        
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"Resampled class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def prepare_data(self, df, target_col='TARGET', test_size=0.2):
        """
        Complete data preparation pipeline
        
        IMPORTANT: This method splits data BEFORE any preprocessing to prevent data leakage.
        
        Args:
            df (DataFrame): Input dataframe
            target_col (str): Name of target column
            test_size (float): Proportion of test data
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("Starting data preparation...")
        
        # Clean data
        df_clean = self.clean_data(df)
        print(f"Data cleaned. Shape: {df_clean.shape}")
        
        # Separate features and target
        X = df_clean.drop(columns=[target_col, 'SK_ID_CURR'])
        y = df_clean[target_col]
        
        # Identify feature types
        self.identify_feature_types(X)
        
        # Create preprocessor (not fitted yet)
        self.create_preprocessor(self.numeric_features, self.categorical_features)
        
        # Split data - THIS MUST HAPPEN BEFORE ANY FITTING
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.random_state
        )
        print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def fit_transform_processed_data(self, X_train, y_train):
        """
        Fit preprocessor, apply SMOTE, and select features
        
        IMPORTANT: All operations here are fitted on TRAINING DATA ONLY.
        
        Args:
            X_train (DataFrame): Training features
            y_train (Series): Training target
            
        Returns:
            tuple: (X_train_resampled, y_train_resampled, selector)
        """
        print("Fitting preprocessor and transforming training data...")
        
        # 1. Fit preprocessor on training data only
        X_train_processed = self.preprocessor.fit_transform(X_train)
        
        # 2. Get feature names after encoding
        self.feature_names_after_encoding = (self.numeric_features + 
                        list(self.preprocessor.named_transformers_['cat']
                             .named_steps['onehot'].get_feature_names_out(
                                 self.categorical_features)))
        
        X_train_df = pd.DataFrame(X_train_processed, columns=self.feature_names_after_encoding)
        print(f"Processed training shape: {X_train_df.shape}")
        
        # 3. Feature selection on training data only
        X_train_selected, selector = self.select_features(X_train_df, y_train)
        
        # 4. Apply SMOTE to training data only
        X_train_resampled, y_train_resampled = self.apply_smote(X_train_selected, y_train)
        
        print("Preprocessing complete!")
        return X_train_resampled, y_train_resampled, selector
    
    def transform_test_data(self, X_test):
        """
        Transform test data using fitted preprocessor
        
        IMPORTANT: Uses the fitted preprocessor and selected features from training.
        No fitting happens here - prevents data leakage.
        
        Args:
            X_test (DataFrame): Test features
            
        Returns:
            DataFrame: Transformed test data
        """
        print("Transforming test data...")
        
        # 1. Transform using fitted preprocessor (no fitting!)
        X_test_processed = self.preprocessor.transform(X_test)
        
        # 2. Create DataFrame with feature names
        X_test_df = pd.DataFrame(X_test_processed, columns=self.feature_names_after_encoding)
        
        # 3. Select only features selected during training
        X_test_selected = X_test_df[self.selected_features]
        print(f"Test data shape after transformation: {X_test_selected.shape}")
        
        return X_test_selected
    
    def save_preprocessor(self, path='../models/preprocessor.pkl'):
        """
        Save the fitted preprocessor pipeline only (not the entire class)
        
        Args:
            path (str): Path to save the preprocessor
        """
        if self.preprocessor is None:
            print("Error: Preprocessor not fitted yet!")
            return
        
        # Save only the fitted pipeline
        joblib.dump(self.preprocessor, path)
        print(f"Preprocessor pipeline saved to {path}")
        
        # Also save selected features separately
        if self.selected_features:
            with open('../models/selected_features.txt', 'w') as f:
                for feat in self.selected_features:
                    f.write(f"{feat}\n")
            print(f"Selected features saved to ../models/selected_features.txt")


def main():
    """
    Test the preprocessor with sample data
    """
    # Load data
    print("Loading data...")
    df = pd.read_csv('../data/application_train.csv')
    print(f"Data loaded: {df.shape}")
    
    # Initialize preprocessor
    preprocessor = CreditDataPreprocessor(random_state=42)
    
    # Prepare data (splits before any fitting)
    print("\nPreparing data...")
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Fit and transform (all on training data only)
    print("\nFitting and transforming data...")
    X_train_processed, y_train_processed, selector = preprocessor.fit_transform_processed_data(
        X_train, y_train
    )
    
    # Transform test data (no fitting)
    X_test_processed = preprocessor.transform_test_data(X_test)
    
    print(f"\nProcessed training shape: {X_train_processed.shape}")
    print(f"Processed test shape: {X_test_processed.shape}")
    
    # Save processed data
    print("\nSaving processed data...")
    joblib.dump((X_train_processed, y_train_processed, X_test_processed, y_test), 
                '../data/processed_data.pkl')
    preprocessor.save_preprocessor()
    
    print("\nPreprocessing completed successfully!")


if __name__ == '__main__':
    main()