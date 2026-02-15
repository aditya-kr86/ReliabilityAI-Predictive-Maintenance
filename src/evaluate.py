"""
Evaluation Module for Predictive Maintenance
=============================================
Comprehensive model evaluation with:
- ROC/PR curves
- Confusion matrices
- Cost-sensitive analysis
- SHAP explainability
- Threshold optimization
"""

import os
import sys
import json
import logging
from typing import Dict, List, Tuple, Optional, Any
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
import xgboost as xgb

# SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Install with: pip install shap")

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for predictive maintenance.
    
    Features:
    - Binary and multiclass metrics
    - ROC and PR curve analysis
    - Threshold optimization
    - Cost-sensitive evaluation
    - SHAP explainability
    """
    
    def __init__(
        self,
        stage1_model: xgb.XGBClassifier,
        stage2_model: xgb.XGBClassifier,
        feature_columns: List[str],
        label_mapping: Dict[int, str],
        threshold: float = 0.3
    ):
        """
        Initialize evaluator.
        
        Args:
            stage1_model: Trained binary classifier
            stage2_model: Trained multiclass classifier
            feature_columns: List of feature names
            label_mapping: Mapping from encoded labels to names
            threshold: Classification threshold for Stage 1
        """
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.feature_columns = feature_columns
        self.label_mapping = label_mapping
        self.threshold = threshold
        
        # Cost parameters (customizable)
        self.cost_params = {
            'false_negative': 10000,  # Cost of missing a failure (machine crash)
            'false_positive': 500,    # Cost of unnecessary inspection
            'true_positive': 1000,    # Cost of preventive maintenance (saved crash)
            'true_negative': 0        # No cost for correct no-failure prediction
        }
        
        # Results storage
        self.evaluation_results: Dict = {}
    
    def set_cost_parameters(self, cost_params: Dict[str, float]) -> None:
        """
        Set custom cost parameters for cost-sensitive analysis.
        
        Args:
            cost_params: Dictionary with cost values
        """
        self.cost_params.update(cost_params)
        logger.info(f"Updated cost parameters: {self.cost_params}")
    
    def evaluate_stage1(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        plot: bool = True,
        save_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive Stage 1 evaluation.
        
        Args:
            X_test: Test features
            y_test: Test labels
            plot: Whether to generate plots
            save_dir: Directory to save plots
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("=" * 50)
        logger.info("STAGE 1 EVALUATION (Binary Classification)")
        logger.info("=" * 50)
        
        # Get predictions
        y_prob = self.stage1_model.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.5).astype(int)
        y_pred_tuned = (y_prob >= self.threshold).astype(int)
        
        # Calculate metrics
        results = {
            'threshold_default': self._calculate_binary_metrics(y_test, y_pred_default, y_prob),
            'threshold_tuned': self._calculate_binary_metrics(y_test, y_pred_tuned, y_prob),
            'optimal_threshold': self._find_optimal_threshold(y_test, y_prob),
            'cost_analysis': self._cost_sensitive_analysis(y_test, y_pred_tuned)
        }
        
        # Log results
        self._log_stage1_results(results)
        
        # Generate plots
        if plot:
            self._plot_roc_curve(y_test, y_prob, save_dir)
            self._plot_pr_curve(y_test, y_prob, save_dir)
            self._plot_confusion_matrix(y_test, y_pred_tuned, 
                                       ['No Failure', 'Failure'], 
                                       'Stage 1', save_dir)
            self._plot_threshold_analysis(y_test, y_prob, save_dir)
        
        self.evaluation_results['stage1'] = results
        return results
    
    def evaluate_stage2(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        y_binary_test: pd.Series,
        plot: bool = True,
        save_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive Stage 2 evaluation.
        
        Args:
            X_test: Test features
            y_test: Multiclass test labels
            y_binary_test: Binary test labels (for filtering)
            plot: Whether to generate plots
            save_dir: Directory to save plots
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("\n" + "=" * 50)
        logger.info("STAGE 2 EVALUATION (Multiclass Classification)")
        logger.info("=" * 50)
        
        # Filter to failure cases only
        failure_mask = y_binary_test == 1
        X_fail = X_test[failure_mask]
        y_fail = y_test[failure_mask]
        
        if len(X_fail) == 0:
            logger.warning("No failure cases in test set")
            return {}
        
        # Get predictions
        y_pred = self.stage2_model.predict(X_fail)
        y_prob = self.stage2_model.predict_proba(X_fail)
        
        # Calculate metrics
        results = {
            'accuracy': accuracy_score(y_fail, y_pred),
            'precision_macro': precision_score(y_fail, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_fail, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_fail, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_fail, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_fail, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_fail, y_pred, average='weighted', zero_division=0),
            'classification_report': classification_report(
                y_fail, y_pred, 
                target_names=[self.label_mapping.get(i, f'Class_{i}') 
                             for i in sorted(y_fail.unique())],
                output_dict=True
            )
        }
        
        # Log results
        logger.info("\n=== Stage 2 Metrics ===")
        for k, v in results.items():
            if k != 'classification_report':
                logger.info(f"  {k}: {v:.4f}")
        
        # Generate plots
        if plot:
            class_names = [self.label_mapping.get(i, f'Class_{i}') 
                          for i in sorted(y_fail.unique())]
            self._plot_confusion_matrix(y_fail, y_pred, class_names, 
                                       'Stage 2', save_dir)
            self._plot_multiclass_pr(y_fail, y_prob, class_names, save_dir)
        
        self.evaluation_results['stage2'] = results
        return results
    
    def _calculate_binary_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """Calculate comprehensive binary classification metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_prob),
            'pr_auc': average_precision_score(y_true, y_prob),
            'specificity': recall_score(y_true, y_pred, pos_label=0, zero_division=0),
            'false_negative_rate': 1 - recall_score(y_true, y_pred, zero_division=0)
        }
    
    def _find_optimal_threshold(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        metric: str = 'f1'
    ) -> Dict[str, float]:
        """
        Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            metric: Metric to optimize ('f1', 'recall', 'youden')
            
        Returns:
            Dictionary with optimal thresholds
        """
        thresholds = np.arange(0.1, 0.9, 0.05)
        results = []
        
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            results.append({
                'threshold': thresh,
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'youden': (recall_score(y_true, y_pred, zero_division=0) + 
                          recall_score(y_true, y_pred, pos_label=0, zero_division=0) - 1)
            })
        
        df = pd.DataFrame(results)
        
        return {
            'optimal_f1_threshold': df.loc[df['f1'].idxmax(), 'threshold'],
            'optimal_recall_threshold': df.loc[df['recall'].idxmax(), 'threshold'],
            'optimal_youden_threshold': df.loc[df['youden'].idxmax(), 'threshold'],
            'max_f1': df['f1'].max(),
            'max_recall': df['recall'].max()
        }
    
    def _cost_sensitive_analysis(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Perform cost-sensitive analysis.
        
        Calculates business impact of predictions.
        """
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate costs
        total_cost = (
            fn * self.cost_params['false_negative'] +
            fp * self.cost_params['false_positive'] +
            tp * self.cost_params['true_positive'] +
            tn * self.cost_params['true_negative']
        )
        
        # Cost of missing all failures (baseline)
        baseline_cost = y_true.sum() * self.cost_params['false_negative']
        
        # Cost savings
        savings = baseline_cost - total_cost
        savings_percentage = (savings / baseline_cost * 100) if baseline_cost > 0 else 0
        
        return {
            'confusion_matrix': {
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_positives': int(tp)
            },
            'cost_breakdown': {
                'fn_cost': fn * self.cost_params['false_negative'],
                'fp_cost': fp * self.cost_params['false_positive'],
                'tp_cost': tp * self.cost_params['true_positive'],
                'tn_cost': tn * self.cost_params['true_negative']
            },
            'total_cost': total_cost,
            'baseline_cost': baseline_cost,
            'cost_savings': savings,
            'savings_percentage': savings_percentage,
            'cost_per_sample': total_cost / len(y_true)
        }
    
    def _log_stage1_results(self, results: Dict) -> None:
        """Log Stage 1 evaluation results."""
        logger.info("\n=== Metrics with Default Threshold (0.5) ===")
        for k, v in results['threshold_default'].items():
            logger.info(f"  {k}: {v:.4f}")
        
        logger.info(f"\n=== Metrics with Tuned Threshold ({self.threshold}) ===")
        for k, v in results['threshold_tuned'].items():
            logger.info(f"  {k}: {v:.4f}")
        
        logger.info("\n=== Optimal Thresholds ===")
        for k, v in results['optimal_threshold'].items():
            logger.info(f"  {k}: {v:.4f}")
        
        logger.info("\n=== Cost-Sensitive Analysis ===")
        cost = results['cost_analysis']
        logger.info(f"  Confusion Matrix: {cost['confusion_matrix']}")
        logger.info(f"  Total Cost: ${cost['total_cost']:,.2f}")
        logger.info(f"  Baseline Cost (all failures missed): ${cost['baseline_cost']:,.2f}")
        logger.info(f"  Cost Savings: ${cost['cost_savings']:,.2f} ({cost['savings_percentage']:.1f}%)")
        logger.info(f"  False Negative Cost: ${cost['cost_breakdown']['fn_cost']:,.2f}")
        logger.info(f"  False Positive Cost: ${cost['cost_breakdown']['fp_cost']:,.2f}")
    
    def _plot_roc_curve(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        save_dir: Optional[str] = None
    ) -> None:
        """Plot ROC curve."""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        
        # Mark current threshold
        idx = np.argmin(np.abs(thresholds - self.threshold))
        plt.scatter([fpr[idx]], [tpr[idx]], marker='o', color='red', s=100,
                   label=f'Current Threshold ({self.threshold})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate (Recall)')
        plt.title('ROC Curve - Stage 1 Binary Classification')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_pr_curve(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        save_dir: Optional[str] = None
    ) -> None:
        """Plot Precision-Recall curve."""
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkorange', lw=2,
                 label=f'PR Curve (AUC = {pr_auc:.3f})')
        
        # Baseline (random classifier)
        baseline = y_true.mean()
        plt.axhline(y=baseline, color='navy', lw=2, linestyle='--',
                   label=f'Baseline ({baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve - Stage 1 Binary Classification')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'pr_curve.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrix(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        class_names: List[str],
        stage: str,
        save_dir: Optional[str] = None
    ) -> None:
        """Plot confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {stage}')
        
        if save_dir:
            filename = f'confusion_matrix_{stage.lower().replace(" ", "_")}.png'
            plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_threshold_analysis(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        save_dir: Optional[str] = None
    ) -> None:
        """Plot metrics vs threshold."""
        thresholds = np.arange(0.1, 0.9, 0.02)
        metrics = {'threshold': [], 'precision': [], 'recall': [], 'f1': []}
        
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            metrics['threshold'].append(thresh)
            metrics['precision'].append(precision_score(y_true, y_pred, zero_division=0))
            metrics['recall'].append(recall_score(y_true, y_pred, zero_division=0))
            metrics['f1'].append(f1_score(y_true, y_pred, zero_division=0))
        
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['threshold'], metrics['precision'], label='Precision', lw=2)
        plt.plot(metrics['threshold'], metrics['recall'], label='Recall', lw=2)
        plt.plot(metrics['threshold'], metrics['f1'], label='F1-Score', lw=2)
        plt.axvline(x=self.threshold, color='red', linestyle='--', 
                   label=f'Current Threshold ({self.threshold})')
        
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.title('Metrics vs Classification Threshold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'threshold_analysis.png'), 
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_multiclass_pr(
        self,
        y_true: pd.Series,
        y_prob: np.ndarray,
        class_names: List[str],
        save_dir: Optional[str] = None
    ) -> None:
        """Plot PR curves for each class."""
        from sklearn.preprocessing import label_binarize
        
        classes = sorted(y_true.unique())
        n_classes = len(classes)
        
        if n_classes < 2:
            return
        
        y_true_bin = label_binarize(y_true, classes=classes)
        
        plt.figure(figsize=(10, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        
        for i, (class_idx, color) in enumerate(zip(classes, colors)):
            if i < y_true_bin.shape[1] and i < y_prob.shape[1]:
                precision, recall, _ = precision_recall_curve(
                    y_true_bin[:, i], y_prob[:, i]
                )
                pr_auc = average_precision_score(y_true_bin[:, i], y_prob[:, i])
                class_name = class_names[i] if i < len(class_names) else f'Class {class_idx}'
                plt.plot(recall, precision, color=color, lw=2,
                        label=f'{class_name} (AUC = {pr_auc:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves per Class - Stage 2')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'multiclass_pr_curves.png'),
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def explain_with_shap(
        self,
        X_test: pd.DataFrame,
        stage: int = 1,
        num_samples: int = 100,
        save_dir: Optional[str] = None
    ) -> Optional[shap.Explanation]:
        """
        Generate SHAP explanations.
        
        Args:
            X_test: Test features
            stage: Which model to explain (1 or 2)
            num_samples: Number of samples for SHAP
            save_dir: Directory to save plots
            
        Returns:
            SHAP Explanation object
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available. Install with: pip install shap")
            return None
        
        logger.info(f"\nGenerating SHAP explanations for Stage {stage}...")
        
        model = self.stage1_model if stage == 1 else self.stage2_model
        
        # Sample data for efficiency
        if len(X_test) > num_samples:
            X_sample = X_test.sample(num_samples, random_state=42)
        else:
            X_sample = X_test
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_sample)
        
        # Save plots
        if save_dir:
            # Summary plot
            plt.figure(figsize=(12, 8))
            if stage == 1:
                shap.summary_plot(shap_values, X_sample, show=False)
            else:
                # For multiclass, plot each class
                shap.summary_plot(shap_values, X_sample, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'shap_summary_stage{stage}.png'),
                       dpi=150, bbox_inches='tight')
            plt.close()
            
            # Bar plot for feature importance
            plt.figure(figsize=(10, 8))
            if stage == 1:
                shap.plots.bar(shap_values, show=False)
            else:
                shap.plots.bar(shap_values, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'shap_bar_stage{stage}.png'),
                       dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"SHAP plots saved to {save_dir}")
        
        return shap_values
    
    def explain_single_prediction(
        self,
        X_single: pd.DataFrame,
        stage: int = 1
    ) -> Dict[str, Any]:
        """
        Explain a single prediction.
        
        Args:
            X_single: Single sample features
            stage: Which model to explain
            
        Returns:
            Dictionary with prediction and explanation
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available for explanations")
            return {}
        
        model = self.stage1_model if stage == 1 else self.stage2_model
        
        # Get prediction
        if stage == 1:
            prob = model.predict_proba(X_single)[0, 1]
            pred = int(prob >= self.threshold)
            pred_label = 'Failure' if pred == 1 else 'No Failure'
        else:
            pred = int(model.predict(X_single)[0])
            prob = model.predict_proba(X_single)[0, pred]
            pred_label = self.label_mapping.get(pred, f'Class_{pred}')
        
        # Get SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_single)
        
        # Get top contributing features
        if stage == 1:
            feature_contributions = pd.DataFrame({
                'feature': self.feature_columns,
                'shap_value': shap_values.values[0]
            }).sort_values('shap_value', key=abs, ascending=False)
        else:
            # For multiclass, use the predicted class
            feature_contributions = pd.DataFrame({
                'feature': self.feature_columns,
                'shap_value': shap_values.values[0, :, pred]
            }).sort_values('shap_value', key=abs, ascending=False)
        
        return {
            'prediction': pred,
            'prediction_label': pred_label,
            'probability': float(prob),
            'top_features': feature_contributions.head(10).to_dict('records'),
            'shap_base_value': float(explainer.expected_value[0] if stage == 2 else explainer.expected_value)
        }
    
    def generate_report(self, save_path: str) -> None:
        """
        Generate comprehensive evaluation report.
        
        Args:
            save_path: Path to save JSON report
        """
        report = {
            'evaluation_timestamp': pd.Timestamp.now().isoformat(),
            'threshold': self.threshold,
            'cost_parameters': self.cost_params,
            'results': self.evaluation_results
        }
        
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to {save_path}")


def load_and_evaluate(
    model_dir: str,
    data_path: str,
    output_dir: str
) -> ModelEvaluator:
    """
    Load models and run full evaluation.
    
    Args:
        model_dir: Directory containing trained models
        data_path: Path to test data
        output_dir: Directory to save outputs
        
    Returns:
        ModelEvaluator instance
    """
    import pickle
    
    # Load models
    latest_dir = os.path.join(model_dir, 'latest')
    if not os.path.exists(latest_dir):
        raise FileNotFoundError(f"Model directory not found: {latest_dir}")
    
    stage1_model = xgb.XGBClassifier()
    stage1_model.load_model(os.path.join(latest_dir, 'stage1_binary.json'))
    
    stage2_model = xgb.XGBClassifier()
    stage2_model.load_model(os.path.join(latest_dir, 'stage2_multiclass.json'))
    
    # Load artifacts
    with open(os.path.join(latest_dir, 'artifacts.json'), 'r') as f:
        artifacts = json.load(f)
    
    # Prepare test data
    from data_processing import DataProcessor
    from feature_engineering import create_features
    
    processor = DataProcessor(data_path)
    processor.preprocess()
    X, y_binary, y_multiclass = processor.get_feature_matrix()
    
    # Add temperature columns for feature engineering
    X['Air_temperature_K'] = processor.processed_data['Air_temperature_K'].values
    X['Process_temperature_K'] = processor.processed_data['Process_temperature_K'].values
    
    # Apply feature engineering
    X_engineered = create_features(X)
    X_engineered = X_engineered[artifacts['feature_columns']]
    
    # Create evaluator
    evaluator = ModelEvaluator(
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        feature_columns=artifacts['feature_columns'],
        label_mapping=artifacts['label_mapping'],
        threshold=artifacts['threshold']
    )
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Run evaluations
    evaluator.evaluate_stage1(X_engineered, y_binary, plot=True, save_dir=output_dir)
    evaluator.evaluate_stage2(X_engineered, y_multiclass, y_binary, 
                              plot=True, save_dir=output_dir)
    
    # Generate SHAP explanations
    evaluator.explain_with_shap(X_engineered, stage=1, save_dir=output_dir)
    
    # Save report
    evaluator.generate_report(os.path.join(output_dir, 'evaluation_report.json'))
    
    return evaluator


def main():
    """Run evaluation from command line."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(project_root, 'models')
    data_path = os.path.join(project_root, 'data', 'predictive_maintenance.csv')
    output_dir = os.path.join(project_root, 'evaluation_results')
    
    try:
        evaluator = load_and_evaluate(model_dir, data_path, output_dir)
        print(f"\n✅ Evaluation complete! Results saved to {output_dir}")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please run train.py first to train the models.")


if __name__ == "__main__":
    main()
