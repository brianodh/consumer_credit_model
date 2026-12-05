"""
Evaluation Module for Consumer Credit Default Prediction

This module contains the ModelEvaluator class which handles:
- Comprehensive model evaluation
- Statistical significance testing (paired t-test)
- ROC curve visualization
- Confusion matrix visualization
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Comprehensive model evaluation with statistical testing
    
    This class handles:
    1. Evaluating multiple models on the same test data
    2. Paired t-test for statistical significance between models
    3. ROC curve visualization
    4. Confusion matrix visualization
    
    Attributes:
        models (dict): Dictionary of model instances
        X_test (DataFrame): Test features
        y_test (Series): Test target
        results (dict): Dictionary of evaluation results
    """
    
    def __init__(self, models, X_test, y_test):
        """
        Initialize the model evaluator
        
        Args:
            models (dict): Dictionary of model instances (name: model)
            X_test (DataFrame): Test features
            y_test (Series): Test target
        """
        self.models = models
        self.X_test = X_test
        self.y_test = y_test
        self.results = {}
        
    def evaluate_all(self):
        """
        Evaluate all models
        
        Returns:
            dict: Dictionary of evaluation results
        """
        for name, model in self.models.items():
            # Get predictions
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            else:
                y_pred_proba = model.predict(self.X_test)
            
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            self.results[name] = {
                'y_pred_proba': y_pred_proba,
                'y_pred': y_pred,
                'auc': roc_auc_score(self.y_test, y_pred_proba)
            }
            
            print(f"{name:25s} AUC: {self.results[name]['auc']:.4f}")
        
        return self.results
    
    def paired_t_test(self, model1_name, model2_name, n_folds=5):
        """
        Perform paired t-test between two models using cross-validation
        
        The paired t-test determines if the difference in performance
        between two models is statistically significant.
        
        Args:
            model1_name (str): Name of first model
            model2_name (str): Name of second model
            n_folds (int): Number of cross-validation folds
            
        Returns:
            dict: Test results including p-value and significance
        """
        # Get models
        model1 = self.models.get(model1_name)
        model2 = self.models.get(model2_name)
        
        if model1 is None or model2 is None:
            raise ValueError(f"Models {model1_name} or {model2_name} not found")
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scores1 = []
        scores2 = []
        
        print(f"\nPerforming paired t-test: {model1_name} vs {model2_name}")
        print("-" * 40)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(self.X_test, self.y_test)):
            y_val = self.y_test.iloc[val_idx]
            
            # Get predictions from both models
            X_val = self.X_test.iloc[val_idx]
            
            # Model 1 predictions
            if hasattr(model1, 'predict_proba'):
                pred1 = model1.predict_proba(X_val)[:, 1]
            else:
                pred1 = model1.predict(X_val)
                
            # Model 2 predictions
            if hasattr(model2, 'predict_proba'):
                pred2 = model2.predict_proba(X_val)[:, 1]
            else:
                pred2 = model2.predict(X_val)
            
            auc1 = roc_auc_score(y_val, pred1)
            auc2 = roc_auc_score(y_val, pred2)
            
            scores1.append(auc1)
            scores2.append(auc2)
        
        # Paired t-test
        differences = np.array(scores1) - np.array(scores2)
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        
        result = {
            'model1': model1_name,
            'model2': model2_name,
            'mean_diff': np.mean(differences),
            'std_diff': np.std(differences, ddof=1),
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
        
        print(f"Mean difference: {result['mean_diff']:.4f}")
        print(f"p-value: {result['p_value']:.4f}")
        print(f"Statistically significant: {'YES' if result['significant'] else 'NO'}")
        
        return result
    
    def compare_all_models(self, baseline_model):
        """
        Compare all models against a baseline using paired t-test
        
        Args:
            baseline_model (str): Name of the baseline model
            
        Returns:
            DataFrame: Comparison results
        """
        results = []
        
        for model_name in self.models.keys():
            if model_name == baseline_model:
                continue
            
            test_result = self.paired_t_test(baseline_model, model_name)
            results.append({
                'Baseline': baseline_model,
                'Compared_Model': model_name,
                'Mean_AUC_Difference': test_result['mean_diff'],
                'p_value': test_result['p_value'],
                'Significant': test_result['significant']
            })
        
        return pd.DataFrame(results)
    
    def plot_roc_curves(self, save_path='../outputs/figures/roc_curves.png'):
        """
        Plot ROC curves for all models
        
        Args:
            save_path (str): Path to save the figure
        """
        plt.figure(figsize=(10, 8))
        
        for name, result in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
            auc_score = result['auc']
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.4f})', linewidth=2)
        
        # Random classifier line
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison', fontsize=14)
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"ROC curves saved to {save_path}")
    
    def plot_confusion_matrices(self, save_path='../outputs/figures/confusion_matrices.png'):
        """
        Plot confusion matrices for all models
        
        Args:
            save_path (str): Path to save the figure
        """
        n_models = len(self.results)
        n_cols = min(3, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        
        if n_rows == 1:
            axes = [axes]
        axes = axes.flatten() if n_rows > 1 else axes
        
        for idx, (name, result) in enumerate(self.results.items()):
            if idx >= len(axes):
                break
            
            cm = confusion_matrix(self.y_test, result['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
            axes[idx].set_title(f'{name}\nAUC: {result["auc"]:.4f}')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        # Hide unused subplots
        for idx in range(len(self.results), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Confusion matrices saved to {save_path}")
    
    def plot_performance_bar_chart(self, save_path='../outputs/figures/performance_bar_chart.png'):
        """
        Plot performance comparison bar chart
        
        Args:
            save_path (str): Path to save the figure
        """
        metrics = ['auc', 'accuracy', 'precision', 'recall', 'f1']
        
        # Collect all metric values
        data = []
        for name in self.results.keys():
            # Get metrics by evaluating each model
            model = self.models[name]
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            else:
                y_pred_proba = model.predict(self.X_test)
            
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            row = {
                'Model': name,
                'AUC': roc_auc_score(self.y_test, y_pred_proba),
                'Accuracy': accuracy_score(self.y_test, y_pred),
                'Precision': precision_score(self.y_test, y_pred),
                'Recall': recall_score(self.y_test, y_pred),
                'F1': f1_score(self.y_test, y_pred)
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        df_melted = df.melt(id_vars=['Model'], var_name='Metric', value_name='Score')
        
        # Plot
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_melted, x='Metric', y='Score', hue='Model')
        plt.title('Model Performance Comparison', fontsize=14)
        plt.ylabel('Score', fontsize=12)
        plt.xlabel('Metric', fontsize=12)
        plt.ylim(0, 1)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Performance bar chart saved to {save_path}")


def main():
    """
    Test the evaluator with sample data
    """
    import joblib
    from models import BaselineModels, HybridStackingEnsemble
    
    # Load processed data
    print("Loading processed data...")
    X_train, y_train, X_test, y_test = joblib.load('../data/processed_data.pkl')
    
    # Load models
    print("\nLoading models...")
    models = {}
    
    # Load baseline models
    baseline_names = ['logistic_regression', 'xgboost', 'catboost']
    for name in baseline_names:
        try:
            models[name] = joblib.load(f'../models/{name}.pkl')
            print(f"Loaded {name}")
        except FileNotFoundError:
            print(f"Model {name} not found. Train models first.")
            return
    
    # Load hybrid ensemble
    try:
        ensemble = HybridStackingEnsemble()
        ensemble.load_model('../models/hybrid_ensemble.pkl')
        models['hybrid_ensemble'] = ensemble
        print("Loaded hybrid_ensemble")
    except FileNotFoundError:
        print("Hybrid ensemble not found. Train it first.")
        return
    
    # Initialize evaluator
    print("\n" + "="*50)
    print("EVALUATING MODELS")
    print("="*50)
    
    evaluator = ModelEvaluator(models, X_test, y_test)
    
    # Evaluate all models
    evaluator.evaluate_all()
    
    # Perform paired t-tests
    print("\n" + "="*50)
    print("STATISTICAL SIGNIFICANCE TESTS (α = 0.05)")
    print("="*50)
    
    # Compare hybrid ensemble against each baseline
    tests = [
        ('hybrid_ensemble', 'logistic_regression'),
        ('hybrid_ensemble', 'xgboost'),
        ('hybrid_ensemble', 'catboost')
    ]
    
    test_results = []
    for model1, model2 in tests:
        result = evaluator.paired_t_test(model1, model2)
        test_results.append(result)
    
    # Summary table
    print("\n" + "="*50)
    print("SUMMARY OF STATISTICAL TESTS")
    print("="*50)
    summary_df = pd.DataFrame(test_results)
    print(summary_df[['model1', 'model2', 'mean_diff', 'p_value', 'significant']].round(4))
    
    # Generate visualizations
    print("\n" + "="*50)
    print("GENERATING VISUALIZATIONS")
    print("="*50)
    
    evaluator.plot_roc_curves()
    evaluator.plot_confusion_matrices()
    evaluator.plot_performance_bar_chart()
    
    print("\nEvaluation completed successfully!")


if __name__ == '__main__':
    main()