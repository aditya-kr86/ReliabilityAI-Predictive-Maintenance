"""
Data Processing Module for Predictive Maintenance
==================================================
Handles data loading, cleaning, validation, and preprocessing.
"""

import os
import logging
from typing import Tuple, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Industrial-grade data processor for predictive maintenance datasets.
    
    Features:
    - Data validation and quality checks
    - Missing value handling
    - Encoding categorical variables
    - Train/test splitting with stratification
    """
    
    def __init__(self, data_path: str):
        """
        Initialize DataProcessor with path to data.
        
        Args:
            data_path: Path to the CSV file
        """
        self.data_path = data_path
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: Optional[StandardScaler] = None
        
        # Define column types
        self.categorical_cols = ['Type']
        self.numerical_cols = [
            'Air_temperature_K',
            'Process_temperature_K',
            'Rotational_speed_rpm',
            'Torque_Nm',
            'Tool_wear_min'
        ]
        
        # Column name mapping for sanitization
        self.column_rename_map = {
            'Air temperature [K]': 'Air_temperature_K',
            'Process temperature [K]': 'Process_temperature_K',
            'Rotational speed [rpm]': 'Rotational_speed_rpm',
            'Torque [Nm]': 'Torque_Nm',
            'Tool wear [min]': 'Tool_wear_min'
        }
        self.target_binary = 'Target'
        self.target_multiclass = 'Failure Type'
        self.id_cols = ['UDI', 'Product ID']
        
        # Failure type mapping for consistency
        self.failure_type_mapping = {
            'No Failure': 0,
            'Heat Dissipation Failure': 1,
            'Power Failure': 2,
            'Overstrain Failure': 3,
            'Tool Wear Failure': 4,
            'Random Failures': 5
        }
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file with validation.
        
        Returns:
            DataFrame with raw data
            
        Raises:
            FileNotFoundError: If data file doesn't exist
            ValueError: If data validation fails
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        logger.info(f"Loading data from {self.data_path}")
        self.raw_data = pd.read_csv(self.data_path)
        
        # Sanitize column names (remove brackets and special characters)
        self.raw_data = self.raw_data.rename(columns=self.column_rename_map)
        
        # Validate data
        self._validate_data()
        
        logger.info(f"Loaded {len(self.raw_data)} records with {len(self.raw_data.columns)} columns")
        return self.raw_data
    
    def _validate_data(self) -> None:
        """Validate data integrity and structure."""
        required_cols = (
            self.id_cols + 
            self.categorical_cols + 
            self.numerical_cols + 
            [self.target_binary, self.target_multiclass]
        )
        
        missing_cols = set(required_cols) - set(self.raw_data.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Check for data quality issues
        null_counts = self.raw_data[required_cols].isnull().sum()
        if null_counts.any():
            logger.warning(f"Null values detected:\n{null_counts[null_counts > 0]}")
    
    def get_class_distribution(self) -> Dict[str, pd.Series]:
        """
        Get class distribution for both targets.
        
        Returns:
            Dictionary with binary and multiclass distributions
        """
        if self.raw_data is None:
            self.load_data()
        
        return {
            'binary': self.raw_data[self.target_binary].value_counts(normalize=True),
            'multiclass': self.raw_data[self.target_multiclass].value_counts(normalize=True)
        }
    
    def calculate_class_weights(self) -> Dict[str, float]:
        """
        Calculate class weights for imbalanced classification.
        
        Returns:
            Dictionary with scale_pos_weight for binary and class weights for multiclass
        """
        if self.raw_data is None:
            self.load_data()
        
        # Binary classification weight
        neg_count = (self.raw_data[self.target_binary] == 0).sum()
        pos_count = (self.raw_data[self.target_binary] == 1).sum()
        scale_pos_weight = neg_count / pos_count
        
        # Multiclass weights (inverse frequency)
        failure_data = self.raw_data[self.raw_data[self.target_binary] == 1]
        failure_counts = failure_data[self.target_multiclass].value_counts()
        total_failures = len(failure_data)
        multiclass_weights = {
            k: total_failures / v for k, v in failure_counts.items()
        }
        
        logger.info(f"Binary scale_pos_weight: {scale_pos_weight:.2f}")
        logger.info(f"Multiclass weights: {multiclass_weights}")
        
        return {
            'scale_pos_weight': scale_pos_weight,
            'multiclass_weights': multiclass_weights
        }
    
    def preprocess(self, handle_missing: str = 'drop') -> pd.DataFrame:
        """
        Preprocess raw data.
        
        Args:
            handle_missing: Strategy for missing values ('drop', 'mean', 'median')
            
        Returns:
            Preprocessed DataFrame
        """
        if self.raw_data is None:
            self.load_data()
        
        logger.info("Starting data preprocessing...")
        df = self.raw_data.copy()
        
        # Handle missing values
        if handle_missing == 'drop':
            df = df.dropna()
        elif handle_missing == 'mean':
            df[self.numerical_cols] = df[self.numerical_cols].fillna(
                df[self.numerical_cols].mean()
            )
        elif handle_missing == 'median':
            df[self.numerical_cols] = df[self.numerical_cols].fillna(
                df[self.numerical_cols].median()
            )
        
        # Encode categorical variables
        for col in self.categorical_cols:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col])
            self.label_encoders[col] = le
            logger.info(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        # Encode failure type for multiclass
        le_failure = LabelEncoder()
        df['Failure_Type_encoded'] = le_failure.fit_transform(df[self.target_multiclass])
        self.label_encoders['Failure_Type'] = le_failure
        
        self.processed_data = df
        logger.info(f"Preprocessing complete. Shape: {df.shape}")
        
        return df
    
    def get_feature_matrix(
        self, 
        include_engineered: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Get feature matrix and targets.
        
        Args:
            include_engineered: Whether to include engineered features
            
        Returns:
            Tuple of (features, binary_target, multiclass_target)
        """
        if self.processed_data is None:
            self.preprocess()
        
        # Base features
        feature_cols = self.numerical_cols + [f'{c}_encoded' for c in self.categorical_cols]
        
        X = self.processed_data[feature_cols].copy()
        y_binary = self.processed_data[self.target_binary]
        y_multiclass = self.processed_data['Failure_Type_encoded']
        
        return X, y_binary, y_multiclass
    
    def split_data(
        self,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        stratify_on: str = 'binary'
    ) -> Dict[str, Tuple]:
        """
        Split data into train/validation/test sets with stratification.
        
        Args:
            test_size: Proportion for test set
            val_size: Proportion for validation set (from remaining after test)
            random_state: Random seed for reproducibility
            stratify_on: Which target to stratify on ('binary' or 'multiclass')
            
        Returns:
            Dictionary with split data
        """
        X, y_binary, y_multiclass = self.get_feature_matrix()
        
        stratify_target = y_binary if stratify_on == 'binary' else y_multiclass
        
        # First split: train+val and test
        X_trainval, X_test, y_bin_trainval, y_bin_test, y_multi_trainval, y_multi_test = \
            train_test_split(
                X, y_binary, y_multiclass,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_target
            )
        
        # Second split: train and val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_bin_train, y_bin_val, y_multi_train, y_multi_val = \
            train_test_split(
                X_trainval, y_bin_trainval, y_multi_trainval,
                test_size=val_ratio,
                random_state=random_state,
                stratify=y_bin_trainval
            )
        
        logger.info(f"Data split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return {
            'train': (X_train, y_bin_train, y_multi_train),
            'val': (X_val, y_bin_val, y_multi_val),
            'test': (X_test, y_bin_test, y_multi_test)
        }
    
    def scale_features(
        self, 
        X_train: pd.DataFrame, 
        X_val: pd.DataFrame = None, 
        X_test: pd.DataFrame = None
    ) -> Tuple:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            X_train: Training features
            X_val: Validation features (optional)
            X_test: Test features (optional)
            
        Returns:
            Scaled feature matrices
        """
        self.scaler = StandardScaler()
        
        # Get numerical column indices
        num_cols = [c for c in X_train.columns if c in self.numerical_cols]
        
        X_train_scaled = X_train.copy()
        X_train_scaled[num_cols] = self.scaler.fit_transform(X_train[num_cols])
        
        result = [X_train_scaled]
        
        if X_val is not None:
            X_val_scaled = X_val.copy()
            X_val_scaled[num_cols] = self.scaler.transform(X_val[num_cols])
            result.append(X_val_scaled)
        
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[num_cols] = self.scaler.transform(X_test[num_cols])
            result.append(X_test_scaled)
        
        return tuple(result) if len(result) > 1 else result[0]
    
    def get_failure_data(self) -> pd.DataFrame:
        """
        Get only failure cases for Stage 2 training.
        
        Returns:
            DataFrame with only failure records
        """
        if self.processed_data is None:
            self.preprocess()
        
        failure_data = self.processed_data[
            self.processed_data[self.target_binary] == 1
        ].copy()
        
        logger.info(f"Failure cases: {len(failure_data)}")
        return failure_data


def main():
    """Example usage of DataProcessor."""
    import os
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'predictive_maintenance.csv')
    
    # Initialize processor
    processor = DataProcessor(data_path)
    
    # Load and explore data
    raw_data = processor.load_data()
    print("\n=== Data Overview ===")
    print(raw_data.info())
    
    # Check class distribution
    print("\n=== Class Distribution ===")
    dist = processor.get_class_distribution()
    print(f"Binary:\n{dist['binary']}")
    print(f"\nMulticlass:\n{dist['multiclass']}")
    
    # Calculate class weights
    print("\n=== Class Weights ===")
    weights = processor.calculate_class_weights()
    print(f"Scale pos weight: {weights['scale_pos_weight']:.2f}")
    
    # Preprocess and split
    processor.preprocess()
    splits = processor.split_data()
    
    print("\n=== Split Sizes ===")
    for name, (X, y_bin, y_multi) in splits.items():
        print(f"{name}: {len(X)} samples")


if __name__ == "__main__":
    main()
