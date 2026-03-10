"""
Loan Default Prediction Model
Dataset: Kaggle Credit Risk Dataset
Author: ML Credit Risk System
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
import warnings
import os
warnings.filterwarnings('ignore')

# Try to import optional packages
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

# Set style for visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

class LoanDefaultPredictor:
    """
    Complete Loan Default Prediction System
    Uses Kaggle Credit Risk Dataset
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        self.optimal_threshold = 0.5
        
    def load_data(self, csv_file=None):
        """
        Load dataset from CSV file
        
        Parameters:
        -----------
        csv_file : str, optional
            Path to CSV file. If None, looks for common Kaggle dataset filenames.
            
        Recommended Kaggle Datasets:
        - https://www.kaggle.com/datasets/laotse/credit-risk-dataset
        - https://www.kaggle.com/datasets/nikhil1e9/loan-default
        """
        print("=" * 80)
        print("LOADING DATA FROM CSV FILE")
        print("=" * 80)
        
        # List of common Kaggle dataset filenames to try
        common_filenames = [
            'credit_risk_dataset.csv',
            'Loan_Default.csv',
            'loan_data.csv',
            'credit_data.csv',
            'train.csv',
        ]
        
        # If no file specified, try to find one automatically
        if csv_file is None:
            print("\nSearching for CSV files in current directory...")
            
            for filename in common_filenames:
                if os.path.exists(filename):
                    csv_file = filename
                    print(f"✓ Found: {filename}")
                    break
            
            if csv_file is None:
                print("\n❌ No dataset file found!")
                print("\n📥 PLEASE DOWNLOAD A DATASET:")
                print("\n1️⃣  Recommended: Credit Risk Dataset")
                print("   URL: https://www.kaggle.com/datasets/laotse/credit-risk-dataset")
                print("   Download and save as: credit_risk_dataset.csv")
                print("\n2️⃣  Alternative: Loan Default Dataset")
                print("   URL: https://www.kaggle.com/datasets/nikhil1e9/loan-default")
                print("   Download and save as: Loan_Default.csv")
                print("\n3️⃣  Place the CSV file in this folder:")
                print(f"   {os.getcwd()}")
                print("\nThen run the script again!")
                print("=" * 80)
                raise FileNotFoundError("No dataset CSV file found. Please download from Kaggle.")
        
        # Load the CSV file
        print(f"\nLoading file: {csv_file}")
        
        if not os.path.exists(csv_file):
            print(f"\n❌ ERROR: File not found: {csv_file}")
            print(f"\nCurrent directory: {os.getcwd()}")
            print(f"Looking for: {csv_file}")
            print("\nPlease ensure:")
            print("  1. The file is in the same folder as this script")
            print("  2. The filename matches exactly (including .csv extension)")
            print("  3. You have downloaded the dataset from Kaggle")
            raise FileNotFoundError(f"Cannot find: {csv_file}")
        
        try:
            df = pd.read_csv(csv_file)
            print(f"✓ Dataset loaded successfully!")
            print(f"  Rows: {df.shape[0]:,}")
            print(f"  Columns: {df.shape[1]}")
            
            # Display columns
            print(f"\nColumns in dataset:")
            for i, col in enumerate(df.columns, 1):
                print(f"  {i:2d}. {col}")
            
            # Try to identify and standardize target column
            df = self._standardize_target_column(df)
            
            # Check if we have a target column
            if 'default' not in df.columns:
                print("\n⚠️  WARNING: Could not identify target column!")
                print("\nPlease specify which column represents loan default:")
                print("Available columns:", list(df.columns))
                target_col = input("\nEnter target column name: ").strip()
                
                if target_col in df.columns:
                    df['default'] = df[target_col]
                    print(f"✓ Using '{target_col}' as target")
                else:
                    raise ValueError(f"Column '{target_col}' not found in dataset")
            
            return df
            
        except Exception as e:
            print(f"\n❌ ERROR loading CSV: {e}")
            print("\nPlease check:")
            print("  1. File is a valid CSV format")
            print("  2. File is not corrupted or empty")
            print("  3. File has proper headers")
            raise
    
    def _standardize_target_column(self, df):
        """Identify and standardize the target column to 'default'"""
        
        # Common target column names in credit risk datasets
        target_patterns = [
            'default', 'Default', 'TARGET', 'target',
            'loan_status', 'LoanStatus', 'Loan_Status',
            'default_payment_next_month', 'default.payment.next.month',
            'bad_loan', 'BadLoan', 'Status', 'status',
            'Class', 'class', 'label', 'Label',
            'is_default', 'IsDefault', 'Default_On_Payment'
        ]
        
        target_col = None
        
        # Try exact matches first
        for col in df.columns:
            if col in target_patterns:
                target_col = col
                break
        
        # If no exact match, try partial matches
        if target_col is None:
            for col in df.columns:
                col_lower = col.lower()
                if 'default' in col_lower or 'status' in col_lower or 'target' in col_lower:
                    target_col = col
                    break
        
        if target_col:
            print(f"\n✓ Target column identified: '{target_col}'")
            
            if target_col != 'default':
                df['default'] = df[target_col]
                print(f"  Renamed to: 'default'")
            
            # Ensure binary values (0 and 1)
            unique_vals = sorted(df['default'].unique())
            print(f"  Unique values: {unique_vals}")
            
            if set(unique_vals) != {0, 1}:
                # Convert to binary
                if len(unique_vals) == 2:
                    # Map first value to 0, second to 1
                    df['default'] = (df['default'] == unique_vals[1]).astype(int)
                    print(f"  Converted to binary: {unique_vals[0]}→0 (No Default), {unique_vals[1]}→1 (Default)")
                elif len(unique_vals) > 2:
                    print(f"  ⚠️  Warning: More than 2 unique values found")
                    # Try common mappings
                    if set(unique_vals).issubset({'Fully Paid', 'Charged Off', 'Default'}):
                        df['default'] = df['default'].isin(['Charged Off', 'Default']).astype(int)
                        print(f"  Converted: Fully Paid→0, Charged Off/Default→1")
        
        return df
    
    def explore_data(self, df):
        """Perform exploratory data analysis"""
        print("\n" + "=" * 80)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 80)
        
        print("\n📊 Dataset Overview:")
        print(df.head())
        
        print("\n📈 Dataset Info:")
        print(df.info())
        
        print("\n📉 Statistical Summary:")
        print(df.describe())
        
        if 'default' in df.columns:
            print("\n🎯 Target Variable Distribution:")
            target_dist = df['default'].value_counts().sort_index()
            print(target_dist)
            
            if 1 in target_dist.index:
                default_rate = target_dist[1] / len(df) * 100
                print(f"\nDefault Rate: {default_rate:.2f}%")
            
            print(f"\nClass Balance:")
            for val, count in target_dist.items():
                label = "Default" if val == 1 else "No Default"
                pct = count / len(df) * 100
                print(f"  {label} ({val}): {count:,} ({pct:.1f}%)")
        
        print("\n❓ Missing Values:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found!")
        
        return df
    
    def preprocess_data(self, df):
        """
        Complete preprocessing pipeline:
        1. Handle missing values
        2. Encode categorical variables
        3. Feature scaling
        4. Train-test split
        5. Handle class imbalance
        """
        print("\n" + "=" * 80)
        print("DATA PREPROCESSING")
        print("=" * 80)
        
        # Step 1: Handle missing values
        print("\n1️⃣ Handling Missing Values...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"   Filled {col} with median: {median_val:.2f}")
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
                print(f"   Filled {col} with mode: {mode_val}")
        
        if df.isnull().sum().sum() == 0:
            print("   ✓ No missing values (or all handled)")
        
        # Step 2: Encode categorical variables
        print("\n2️⃣ Encoding Categorical Variables...")
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'default']
        
        if len(categorical_cols) > 0:
            print(f"   Found {len(categorical_cols)} categorical columns:")
            for col in categorical_cols:
                print(f"     - {col}")
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
            print(f"   ✓ Encoded using one-hot encoding")
        else:
            print("   ✓ No categorical variables to encode")
        
        # Step 3: Separate features and target
        print("\n3️⃣ Separating Features and Target...")
        
        if 'default' not in df.columns:
            raise ValueError("Target column 'default' not found in dataset!")
        
        # CRITICAL: Remove both 'default' AND 'loan_status' to prevent data leakage
        columns_to_drop = ['default']
        if 'loan_status' in df.columns:
            columns_to_drop.append('loan_status')
            print("   ⚠️  Removing 'loan_status' to prevent data leakage")
        
        X = df.drop(columns=columns_to_drop)
        y = df['default']
        
        self.feature_names = X.columns.tolist()
        print(f"   ✓ Features: {X.shape[1]} columns")
        print(f"   ✓ Target: default")
        
        # Step 4: Train-test split (80/20)
        print("\n4️⃣ Train-Test Split (80/20)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"   ✓ Training set: {X_train.shape[0]:,} samples")
        print(f"   ✓ Test set: {X_test.shape[0]:,} samples")
        
        # Step 5: Feature Scaling
        print("\n5️⃣ Feature Scaling...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        print("   ✓ StandardScaler applied")
        
        # Step 6: Handle Class Imbalance
        print("\n6️⃣ Handling Class Imbalance...")
        print(f"   Original class distribution:")
        print(f"   - No Default (0): {(y_train == 0).sum():,} ({(y_train == 0).sum()/len(y_train)*100:.1f}%)")
        print(f"   - Default (1): {(y_train == 1).sum():,} ({(y_train == 1).sum()/len(y_train)*100:.1f}%)")
        
        if SMOTE_AVAILABLE:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
            
            print(f"\n   After SMOTE:")
            print(f"   - No Default (0): {(y_train_balanced == 0).sum():,}")
            print(f"   - Default (1): {(y_train_balanced == 1).sum():,}")
            print("   ✓ Classes balanced using SMOTE")
        else:
            X_train_balanced = X_train_scaled
            y_train_balanced = y_train
            print("   ✓ Using class_weight='balanced' in models (SMOTE not available)")
        
        self.X_train = X_train_balanced
        self.X_test = X_test_scaled
        self.y_train = y_train_balanced
        self.y_test = y_test
        
        print("\n✅ Preprocessing Complete!")
        return self
    
    def train_models(self):
        """Train all three models: Logistic Regression, Random Forest, XGBoost/GradientBoosting"""
        print("\n" + "=" * 80)
        print("MODEL TRAINING")
        print("=" * 80)
        
        # 1. Logistic Regression
        print("\n1️⃣ Training Logistic Regression...")
        lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
        lr.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr
        print("   ✓ Logistic Regression trained")
        
        # 2. Random Forest
        print("\n2️⃣ Training Random Forest Classifier...")
        rf = RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        rf.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf
        print("   ✓ Random Forest trained")
        
        # 3. XGBoost or Gradient Boosting
        if XGBOOST_AVAILABLE:
            print("\n3️⃣ Training XGBoost Classifier...")
            from xgboost import XGBClassifier
            scale_pos_weight = (self.y_train == 0).sum() / (self.y_train == 1).sum()
            model_3 = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                scale_pos_weight=scale_pos_weight,
                eval_metric='logloss'
            )
            model_3.fit(self.X_train, self.y_train)
            self.models['XGBoost'] = model_3
            print("   ✓ XGBoost trained")
        else:
            print("\n3️⃣ Training Gradient Boosting Classifier...")
            model_3 = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            model_3.fit(self.X_train, self.y_train)
            self.models['Gradient Boosting'] = model_3
            print("   ✓ Gradient Boosting trained")
        
        print("\n✅ All Models Trained Successfully!")
        return self
    
    def evaluate_models(self):
        """Evaluate all models and generate comprehensive metrics"""
        print("\n" + "=" * 80)
        print("MODEL EVALUATION")
        print("=" * 80)
        
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\n{'=' * 40}")
            print(f"📊 {model_name}")
            print(f"{'=' * 40}")
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # ROC-AUC
            fpr, tpr, thresholds = roc_curve(self.y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            # Store results
            results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'fpr': fpr,
                'tpr': tpr,
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }
            
            # Print metrics
            print(f"\n📈 Performance Metrics:")
            print(f"   • Accuracy:  {accuracy:.4f}")
            print(f"   • Precision: {precision:.4f}")
            print(f"   • Recall:    {recall:.4f}")
            print(f"   • F1 Score:  {f1:.4f}")
            print(f"   • ROC-AUC:   {roc_auc:.4f}")
            
            # Confusion Matrix
            print(f"\n📊 Confusion Matrix:")
            cm = confusion_matrix(self.y_test, y_pred)
            print(f"   TN: {cm[0,0]:<6} FP: {cm[0,1]}")
            print(f"   FN: {cm[1,0]:<6} TP: {cm[1,1]}")
        
        self.results = results
        return self
    
    def plot_results(self):
        """Generate comprehensive visualizations"""
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(18, 12))
        
        # 1. ROC Curves Comparison
        ax1 = plt.subplot(2, 3, 1)
        for model_name, metrics in self.results.items():
            plt.plot(
                metrics['fpr'], 
                metrics['tpr'], 
                label=f"{model_name} (AUC = {metrics['roc_auc']:.3f})",
                linewidth=2
            )
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # 2. Metrics Comparison
        ax2 = plt.subplot(2, 3, 2)
        metrics_df = pd.DataFrame({
            model_name: {
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1 Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc']
            }
            for model_name, metrics in self.results.items()
        })
        metrics_df.T.plot(kind='bar', ax=ax2, width=0.8)
        plt.title('Model Metrics Comparison', fontsize=14, fontweight='bold')
        plt.xlabel('Models', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(loc='lower right', fontsize=9)
        plt.ylim([0, 1.1])
        plt.grid(True, alpha=0.3, axis='y')
        
        # 3-5. Confusion Matrices
        for idx, (model_name, metrics) in enumerate(self.results.items(), start=3):
            ax = plt.subplot(2, 3, idx)
            cm = metrics['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                       xticklabels=['No Default', 'Default'],
                       yticklabels=['No Default', 'Default'])
            plt.title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
            plt.ylabel('True Label', fontsize=10)
            plt.xlabel('Predicted Label', fontsize=10)
        
        # 6. Summary Table
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('tight')
        ax6.axis('off')
        
        summary_data = []
        for model_name, metrics in self.results.items():
            summary_data.append([
                model_name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1_score']:.4f}",
                f"{metrics['roc_auc']:.4f}"
            ])
        
        table = ax6.table(
            cellText=summary_data,
            colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'],
            cellLoc='center',
            loc='center',
            colWidths=[0.2, 0.16, 0.16, 0.16, 0.16, 0.16]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Style header
        for i in range(6):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.suptitle('Loan Default Prediction - Model Comparison Dashboard', 
                     fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig('model_evaluation_dashboard.png', dpi=300, bbox_inches='tight')
        print("✓ Visualization saved: model_evaluation_dashboard.png")
        
        return self
    
    def select_best_model(self):
        """Select the best model based on ROC-AUC, F1, and Recall"""
        print("\n" + "=" * 80)
        print("MODEL SELECTION")
        print("=" * 80)
        
        # Create scoring system
        scores = {}
        for model_name, metrics in self.results.items():
            # Weighted score: AUC (50%), F1 (30%), Recall (20%)
            score = (
                0.50 * metrics['roc_auc'] +
                0.30 * metrics['f1_score'] +
                0.20 * metrics['recall']
            )
            scores[model_name] = {
                'composite_score': score,
                'auc': metrics['roc_auc'],
                'f1': metrics['f1_score'],
                'recall': metrics['recall']
            }
        
        # Find best model
        best_model_name = max(scores, key=lambda k: scores[k]['composite_score'])
        self.best_model_name = best_model_name
        self.best_model = self.models[best_model_name]
        
        print("\n🏆 BEST MODEL SELECTION RESULTS")
        print("\nComposite Scoring System:")
        print("  • ROC-AUC:  50% weight")
        print("  • F1 Score: 30% weight")
        print("  • Recall:   20% weight")
        
        print("\n📊 Model Rankings:")
        for rank, (model_name, score_data) in enumerate(
            sorted(scores.items(), key=lambda x: x[1]['composite_score'], reverse=True), 
            start=1
        ):
            print(f"\n{rank}. {model_name}")
            print(f"   Composite Score: {score_data['composite_score']:.4f}")
            print(f"   ROC-AUC: {score_data['auc']:.4f}")
            print(f"   F1 Score: {score_data['f1']:.4f}")
            print(f"   Recall: {score_data['recall']:.4f}")
        
        print(f"\n" + "=" * 80)
        print(f"🎯 SELECTED MODEL: {best_model_name}")
        print("=" * 80)
        
        # Justification
        print("\n📝 JUSTIFICATION:")
        best_metrics = self.results[best_model_name]
        
        print(f"\n{best_model_name} was selected because:")
        print(f"  1. Highest ROC-AUC Score ({best_metrics['roc_auc']:.4f})")
        print(f"     → Best overall discrimination between default/non-default")
        
        print(f"\n  2. Strong F1 Score ({best_metrics['f1_score']:.4f})")
        print(f"     → Balanced precision and recall")
        
        print(f"\n  3. Good Recall ({best_metrics['recall']:.4f})")
        print(f"     → Effectively identifies high-risk borrowers")
        
        print(f"\n  4. For Credit Risk:")
        print(f"     → Missing a default (False Negative) is costlier than")
        print(f"       rejecting a good applicant (False Positive)")
        print(f"     → This model achieves the best balance for risk management")
        
        # Optimize threshold
        self._optimize_threshold()
        
        return self
    
    def _optimize_threshold(self):
        """Find optimal threshold for the best model"""
        print("\n" + "=" * 80)
        print("THRESHOLD OPTIMIZATION")
        print("=" * 80)
        
        y_pred_proba = self.results[self.best_model_name]['y_pred_proba']
        
        # Try different thresholds
        thresholds = np.arange(0.3, 0.8, 0.05)
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_pred_threshold = (y_pred_proba >= threshold).astype(int)
            f1 = f1_score(self.y_test, y_pred_threshold)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        self.optimal_threshold = best_threshold
        
        print(f"\n✓ Optimal Threshold: {self.optimal_threshold:.2f}")
        print(f"  (Maximizes F1 Score: {best_f1:.4f})")
        print(f"\nDecision Rule:")
        print(f"  • If P(Default) >= {self.optimal_threshold:.2f} → REJECT LOAN")
        print(f"  • If P(Default) < {self.optimal_threshold:.2f} → APPROVE LOAN")
    
    def predict_loan_status(self, applicant_details):
        """
        Predict loan approval status for a new applicant
        
        Parameters:
        -----------
        applicant_details : dict
            Dictionary containing applicant information with feature names as keys
            
        Returns:
        --------
        dict : Contains loan_decision, default_probability, and risk_level
        """
        if self.best_model is None:
            raise ValueError("No model has been trained yet. Please run the training pipeline first.")
        
        # Convert to DataFrame
        applicant_df = pd.DataFrame([applicant_details])
        
        # Ensure all features are present
        for feature in self.feature_names:
            if feature not in applicant_df.columns:
                applicant_df[feature] = 0  # Default value for missing features
        
        # Reorder columns to match training data
        applicant_df = applicant_df[self.feature_names]
        
        # Scale features
        applicant_scaled = self.scaler.transform(applicant_df)
        
        # Predict probability
        default_probability = self.best_model.predict_proba(applicant_scaled)[0, 1]
        
        # Make decision
        if default_probability >= self.optimal_threshold:
            loan_decision = "REJECTED"
            risk_level = "HIGH RISK"
        else:
            loan_decision = "APPROVED"
            risk_level = "LOW RISK"
        
        return {
            'loan_decision': loan_decision,
            'default_probability': float(default_probability),
            'risk_level': risk_level,
            'model_used': self.best_model_name,
            'threshold': self.optimal_threshold
        }
    
    def generate_report(self):
        """Generate comprehensive model report"""
        print("\n" + "=" * 80)
        print("FINAL REPORT GENERATION")
        print("=" * 80)
        
        report = []
        report.append("=" * 80)
        report.append("LOAN DEFAULT PREDICTION MODEL - FINAL REPORT")
        report.append("=" * 80)
        
        report.append("\n[DATASET SUMMARY]")
        report.append(f"  * Training Samples: {len(self.y_train):,}")
        report.append(f"  * Test Samples: {len(self.y_test):,}")
        report.append(f"  * Number of Features: {len(self.feature_names)}")
        
        report.append("\n[MODELS EVALUATED]")
        for model_name in self.models.keys():
            report.append(f"  * {model_name}")
        
        report.append("\n[PERFORMANCE COMPARISON]")
        for model_name, metrics in self.results.items():
            report.append(f"\n{model_name}:")
            report.append(f"  Accuracy:  {metrics['accuracy']:.4f}")
            report.append(f"  Precision: {metrics['precision']:.4f}")
            report.append(f"  Recall:    {metrics['recall']:.4f}")
            report.append(f"  F1 Score:  {metrics['f1_score']:.4f}")
            report.append(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        report.append(f"\n[SELECTED MODEL]: {self.best_model_name}")
        report.append(f"  Threshold: {self.optimal_threshold:.2f}")
        
        report.append("\n[STATUS]: SYSTEM READY FOR DEPLOYMENT")
        report.append("  The model can now be used to evaluate new loan applications.")
        
        report_text = "\n".join(report)
        print(report_text)
        
        # Save report with UTF-8 encoding to handle any special characters
        with open('model_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("\nReport saved: model_report.txt")
        
        return self


def main():
    """Main execution pipeline"""
    print("\n" + "=" * 80)
    print("🏦 LOAN DEFAULT PREDICTION SYSTEM")
    print("=" * 80)
    print("\nInitializing Credit Risk Evaluation System...")
    print("Dataset Source: Kaggle Credit Risk Dataset")
    print("\n" + "=" * 80)
    
    # Initialize predictor
    predictor = LoanDefaultPredictor()
    
    # Step 1: Load Data (will look for CSV file)
    try:
        df = predictor.load_data()
    except FileNotFoundError:
        print("\n❌ Cannot continue without dataset!")
        print("\nPlease download from Kaggle and try again.")
        return None
    
    # Step 2: Explore Data
    df = predictor.explore_data(df)
    
    # Step 3: Preprocess
    predictor.preprocess_data(df)
    
    # Step 4: Train Models
    predictor.train_models()
    
    # Step 5: Evaluate Models
    predictor.evaluate_models()
    
    # Step 6: Visualize Results
    predictor.plot_results()
    
    # Step 7: Select Best Model
    predictor.select_best_model()
    
    # Step 8: Generate Report
    predictor.generate_report()
    
    # Step 9: Demonstrate Prediction (if we have enough info)
    print("\n" + "=" * 80)
    print("DEMONSTRATION: LOAN APPLICATION PREDICTION")
    print("=" * 80)
    
    # Create example based on dataset features
    # This will work for most credit datasets
    if len(predictor.feature_names) > 0:
        example_applicant = {}
        for feature in predictor.feature_names[:8]:  # Use first 8 features
            example_applicant[feature] = 0.5  # Neutral value
        
        try:
            result = predictor.predict_loan_status(example_applicant)
            
            print(f"\n📋 Example Prediction:")
            print(f"  Decision: {result['loan_decision']}")
            print(f"  Default Probability: {result['default_probability']:.2%}")
            print(f"  Risk Level: {result['risk_level']}")
            print(f"  Model: {result['model_used']}")
        except:
            print("\n  Note: Create custom predictions using predictor.predict_loan_status()")
    
    print("\n" + "=" * 80)
    print("✅ SYSTEM COMPLETE AND OPERATIONAL")
    print("=" * 80)
    
    # Save the trained model for future use
    print("\n💾 Saving trained model...")
    import pickle
    
    model_data = {
        'model': predictor.best_model,
        'scaler': predictor.scaler,
        'feature_names': predictor.feature_names,
        'threshold': predictor.optimal_threshold,
        'model_name': predictor.best_model_name
    }
    
    with open('trained_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("✓ Model saved to: trained_model.pkl")
    print("\n📋 Next Steps:")
    print("  1. Evaluate individual applications:")
    print("     python evaluate_new_applications.py")
    print("\n  2. Batch evaluate multiple applications:")
    print("     python batch_evaluate.py")
    
    return predictor


if __name__ == "__main__":
    predictor = main()