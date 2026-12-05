"""
Models Module for Consumer Credit Default Prediction

This module contains:
1. BaselineModels class - Trains and evaluates individual models
2. HybridStackingEnsemble class - Implements the stacking ensemble
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import catboost as cb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
import joblib
import warnings
warnings.filterwarnings('ignore')


class BaselineModels:
    """
    Train and evaluate baseline models
    
    This class handles training and evaluation of individual models:
    - Logistic Regression (traditional baseline)
    - XGBoost (gradient boosting)
    - CatBoost (gradient boosting with categorical support)
    
    Attributes:
        random_state (int): Random seed for reproducibility
        models (dict): Dictionary of model instances
        results (dict): Dictionary of model evaluation results
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the baseline models trainer
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        
    def create_models(self):
        """
        Create baseline model instances
        
        Returns:
            dict: Dictionary of model instances
        """
        self.models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000, 
                random_state=self.random_state,
                class_weight='balanced'
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            'catboost': cb.CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.01,
                random_seed=self.random_state,
                verbose=0
            )
        }
        return self.models
    
    def evaluate_model(self, model, X_test, y_test):
        """
        Evaluate a single model on test data
        
        Args:
            model: Trained model
            X_test (DataFrame): Test features
            y_test (Series): Test target
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        # Get predictions
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = model.predict(X_test)
            
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        return metrics
    
    def cross_validate_model(self, model, X, y, n_folds=5):
        """
        Perform cross-validation for a model
        
        Args:
            model: Model instance
            X (DataFrame): Features
            y (Series): Target
            n_folds (int): Number of cross-validation folds
            
        Returns:
            tuple: (avg_scores, std_scores)
        """
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)
        cv_scores = {'auc': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_val_fold = y.iloc[val_idx]
            
            # Clone model
            model_fold = model.__class__(**model.get_params())
            
            # Train model
            if isinstance(model_fold, cb.CatBoostClassifier):
                model_fold.fit(X_train_fold, y_train_fold, verbose=0)
            else:
                model_fold.fit(X_train_fold, y_train_fold)
            
            # Evaluate
            metrics = self.evaluate_model(model_fold, X_val_fold, y_val_fold)
            for key in cv_scores.keys():
                cv_scores[key].append(metrics[key])
        
        # Average scores
        avg_scores = {key: np.mean(values) for key, values in cv_scores.items()}
        std_scores = {key: np.std(values) for key, values in cv_scores.items()}
        
        return avg_scores, std_scores
    
    def train_all_baselines(self, X, y, X_test, y_test):
        """
        Train and evaluate all baseline models
        
        Args:
            X (DataFrame): Training features
            y (Series): Training target
            X_test (DataFrame): Test features
            y_test (Series): Test target
            
        Returns:
            dict: Results dictionary
        """
        self.create_models()
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_avg, cv_std = self.cross_validate_model(model, X, y)
            
            # Train on full training data
            if isinstance(model, cb.CatBoostClassifier):
                model.fit(X, y, verbose=0)
            else:
                model.fit(X, y)
            
            # Evaluate on test set
            test_metrics = self.evaluate_model(model, X_test, y_test)
            
            results[name] = {
                'cv_avg': cv_avg,
                'cv_std': cv_std,
                'test_metrics': test_metrics,
                'model': model
            }
            
            print(f"  CV AUC: {cv_avg['auc']:.4f} +/- {cv_std['auc']:.4f}")
            print(f"  Test AUC: {test_metrics['auc']:.4f}")
        
        self.results = results
        return results
    
    def save_models(self, path='../models/'):
        """
        Save trained models
        
        Args:
            path (str): Directory path to save models
        """
        for name, result in self.results.items():
            joblib.dump(result['model'], f"{path}{name}.pkl")
        print(f"Models saved to {path}")


class HybridStackingEnsemble:
    """
    Hybrid stacking ensemble: XGBoost + CatBoost with Logistic Regression meta-learner
    
    This class implements a two-level stacking ensemble:
    - Level 0: XGBoost and CatBoost as base learners
    - Level 1: Logistic Regression as meta-learner
    
    The meta-learner is trained using Out-of-Fold (OOF) predictions to prevent
    data leakage.
    
    Attributes:
        random_state (int): Random seed for reproducibility
        base_models (dict): Dictionary of base model instances
        meta_learner (LogisticRegression): Meta-learner instance
        results (dict): Evaluation results
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the hybrid stacking ensemble
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.base_models = None
        self.meta_learner = None
        self.results = None
        
    def create_base_models(self):
        """
        Create base models (Level 0)
        
        Returns:
            dict: Dictionary of base model instances
        """
        self.base_models = {
            'xgboost': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            'catboost': cb.CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.01,
                random_seed=self.random_state,
                verbose=0
            )
        }
        return self.base_models
    
    def create_meta_learner(self):
        """
        Create meta-learner (Level 1)
        
        Returns:
            LogisticRegression: Meta-learner instance
        """
        self.meta_learner = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            C=1.0,
            class_weight='balanced'
        )
        return self.meta_learner
    
    def fit_base_models(self, X, y):
        """
        Fit base models on training data
        
        Args:
            X (DataFrame): Training features
            y (Series): Training target
            
        Returns:
            dict: Fitted base models
        """
        self.create_base_models()
        
        for name, model in self.base_models.items():
            print(f"Training {name}...")
            if isinstance(model, cb.CatBoostClassifier):
                model.fit(X, y, verbose=0)
            else:
                model.fit(X, y)
        
        return self.base_models
    
    def get_base_predictions(self, X):
        """
        Get predictions from base models
        
        Args:
            X (DataFrame): Features
            
        Returns:
            ndarray: Stacked predictions
        """
        predictions = []
        
        for name, model in self.base_models.items():
            pred_proba = model.predict_proba(X)[:, 1]
            predictions.append(pred_proba)
        
        # Stack predictions
        stacked = np.column_stack(predictions)
        return stacked
    
    def fit_meta_learner(self, X, y, cv_folds=5):
        """
        Fit meta-learner using out-of-fold predictions to prevent data leakage
        
        Args:
            X (DataFrame): Training features
            y (Series): Training target
            cv_folds (int): Number of cross-validation folds
            
        Returns:
            HybridStackingEnsemble: Fitted ensemble
        """
        self.create_base_models()
        self.create_meta_learner()
        
        # Get out-of-fold predictions
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        oof_predictions = np.zeros((len(X), len(self.base_models)))
        
        print(f"Generating out-of-fold predictions ({cv_folds} folds)...")
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            
            # Train base models on fold
            fold_models = {}
            for name, model in self.base_models.items():
                model_fold = model.__class__(**model.get_params())
                if isinstance(model_fold, cb.CatBoostClassifier):
                    model_fold.fit(X_train_fold, y_train_fold, verbose=0)
                else:
                    model_fold.fit(X_train_fold, y_train_fold)
                fold_models[name] = model_fold
            
            # Get predictions for validation fold
            for i, (name, model) in enumerate(fold_models.items()):
                oof_predictions[val_idx, i] = model.predict_proba(X_val_fold)[:, 1]
        
        # Train meta-learner on out-of-fold predictions
        print("Training meta-learner...")
        self.meta_learner.fit(oof_predictions, y)
        
        # Train final base models on full data
        print("Training final base models...")
        self.fit_base_models(X, y)
        
        return self
    
    def predict_proba(self, X):
        """
        Get final predictions (probabilities)
        
        Args:
            X (DataFrame): Features
            
        Returns:
            ndarray: Final prediction probabilities
        """
        # Get base predictions
        base_preds = self.get_base_predictions(X)
        
        # Meta-learner prediction
        final_preds = self.meta_learner.predict_proba(base_preds)[:, 1]
        return final_preds
    
    def predict(self, X):
        """
        Get final class predictions
        
        Args:
            X (DataFrame): Features
            
        Returns:
            ndarray: Final class predictions
        """
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the ensemble
        
        Args:
            X_test (DataFrame): Test features
            y_test (Series): Test target
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred_proba = self.predict_proba(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        return metrics
    
    def save_model(self, path='../models/hybrid_ensemble.pkl'):
        """
        Save the complete ensemble
        
        Args:
            path (str): Path to save the model
        """
        ensemble_data = {
            'base_models': self.base_models,
            'meta_learner': self.meta_learner,
            'random_state': self.random_state
        }
        joblib.dump(ensemble_data, path)
        print(f"Ensemble saved to {path}")
    
    def load_model(self, path='../models/hybrid_ensemble.pkl'):
        """
        Load a saved ensemble
        
        Args:
            path (str): Path to load the model from
        """
        ensemble_data = joblib.load(path)
        self.base_models = ensemble_data['base_models']
        self.meta_learner = ensemble_data['meta_learner']
        self.random_state = ensemble_data['random_state']
        print(f"Ensemble loaded from {path}")


def main():
    """
    Test the models with sample data
    """
    import joblib
    
    # Load processed data
    print("Loading processed data...")
    X_train, y_train, X_test, y_test = joblib.load('../data/processed_data.pkl')
    
    # Test baseline models
    print("\n" + "="*50)
    print("TESTING BASELINE MODELS")
    print("="*50)
    
    baseline = BaselineModels(random_state=42)
    results = baseline.train_all_baselines(X_train, y_train, X_test, y_test)
    baseline.save_models()
    
    # Create comparison table
    comparison_df = pd.DataFrame()
    for name, result in results.items():
        comparison_df.loc[name, 'AUC'] = result['test_metrics']['auc']
        comparison_df.loc[name, 'Accuracy'] = result['test_metrics']['accuracy']
        comparison_df.loc[name, 'Precision'] = result['test_metrics']['precision']
        comparison_df.loc[name, 'Recall'] = result['test_metrics']['recall']
        comparison_df.loc[name, 'F1'] = result['test_metrics']['f1']
    
    print("\nBaseline Model Comparison:")
    print(comparison_df.round(4))
    
    # Test hybrid ensemble
    print("\n" + "="*50)
    print("TESTING HYBRID ENSEMBLE")
    print("="*50)
    
    ensemble = HybridStackingEnsemble(random_state=42)
    ensemble.fit_meta_learner(X_train, y_train, cv_folds=5)
    ensemble_results = ensemble.evaluate(X_test, y_test)
    
    print(f"\nHybrid Ensemble Results:")
    print(f"  AUC: {ensemble_results['auc']:.4f}")
    print(f"  Accuracy: {ensemble_results['accuracy']:.4f}")
    print(f"  Precision: {ensemble_results['precision']:.4f}")
    print(f"  Recall: {ensemble_results['recall']:.4f}")
    print(f"  F1: {ensemble_results['f1']:.4f}")
    
    # Save ensemble
    ensemble.save_model()
    
    # Final comparison
    comparison_df.loc['Hybrid Ensemble'] = ensemble_results.values()
    print("\nFinal Model Comparison:")
    print(comparison_df.round(4))
    
    # Save comparison
    comparison_df.to_csv('../outputs/results/final_comparison.csv')
    print("\nResults saved to ../outputs/results/final_comparison.csv")


if __name__ == '__main__':
    main()