"""
Batch Loan Application Evaluator
Evaluate multiple loan applications from a CSV file
"""

import pandas as pd
import pickle
from datetime import datetime


def load_trained_model(filename='trained_model.pkl'):
    """Load the trained model"""
    with open(filename, 'rb') as f:
        return pickle.load(f)


def evaluate_batch_applications(csv_file, model_data):
    """
    Evaluate multiple loan applications from CSV file
    
    Parameters:
    -----------
    csv_file : str
        Path to CSV file with loan applications
    model_data : dict
        Trained model data
        
    Returns:
    --------
    pandas.DataFrame : Results with decisions
    """
    
    # Load applications
    applications = pd.read_csv(csv_file)
    print(f"\nLoaded {len(applications)} applications from {csv_file}")
    
    # Store original data
    results = applications.copy()
    
    # One-hot encode categorical variables (matching training)
    categorical_mappings = {
        'person_home_ownership': ['MORTGAGE', 'OTHER', 'OWN', 'RENT'],
        'loan_intent': ['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT', 
                       'MEDICAL', 'PERSONAL', 'VENTURE'],
        'loan_grade': ['A', 'B', 'C', 'D', 'E', 'F', 'G'],
        'cb_person_default_on_file': ['N', 'Y']
    }
    
    # Encode
    X = applications.copy()
    for col, categories in categorical_mappings.items():
        if col in X.columns:
            for cat in categories[1:]:  # Skip first
                new_col = f"{col}_{cat}"
                X[new_col] = (X[col] == cat).astype(int)
            X = X.drop(columns=[col])
    
    # Ensure all features present
    for feature in model_data['feature_names']:
        if feature not in X.columns:
            X[feature] = 0
    
    # Reorder
    X = X[model_data['feature_names']]
    
    # Scale
    X_scaled = model_data['scaler'].transform(X)
    
    # Predict
    probabilities = model_data['model'].predict_proba(X_scaled)[:, 1]
    decisions = ['APPROVED' if p < model_data['threshold'] else 'REJECTED' 
                for p in probabilities]
    risk_levels = ['LOW RISK' if p < model_data['threshold'] else 'HIGH RISK' 
                  for p in probabilities]
    
    # Add results
    results['default_probability'] = probabilities
    results['decision'] = decisions
    results['risk_level'] = risk_levels
    results['evaluated_by'] = model_data['model_name']
    results['evaluation_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    return results


def generate_evaluation_report(results):
    """Generate summary report"""
    
    print("\n" + "=" * 80)
    print("BATCH EVALUATION SUMMARY")
    print("=" * 80)
    
    total = len(results)
    approved = (results['decision'] == 'APPROVED').sum()
    rejected = (results['decision'] == 'REJECTED').sum()
    
    print(f"\nTotal Applications: {total}")
    print(f"  Approved: {approved} ({approved/total*100:.1f}%)")
    print(f"  Rejected: {rejected} ({rejected/total*100:.1f}%)")
    
    print(f"\nRisk Distribution:")
    print(f"  Low Risk:  {(results['risk_level'] == 'LOW RISK').sum()}")
    print(f"  High Risk: {(results['risk_level'] == 'HIGH RISK').sum()}")
    
    print(f"\nDefault Probability Statistics:")
    print(f"  Mean: {results['default_probability'].mean():.2%}")
    print(f"  Median: {results['default_probability'].median():.2%}")
    print(f"  Min: {results['default_probability'].min():.2%}")
    print(f"  Max: {results['default_probability'].max():.2%}")
    
    if 'loan_amnt' in results.columns:
        approved_amount = results[results['decision'] == 'APPROVED']['loan_amnt'].sum()
        rejected_amount = results[results['decision'] == 'REJECTED']['loan_amnt'].sum()
        
        print(f"\nLoan Amounts:")
        print(f"  Approved Total: ${approved_amount:,.2f}")
        print(f"  Rejected Total: ${rejected_amount:,.2f}")
        print(f"  Total Requested: ${approved_amount + rejected_amount:,.2f}")
    
    print("\n" + "=" * 80)


def save_results(results, output_file):
    """Save evaluation results to CSV"""
    results.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")


def main():
    """Main batch evaluation function"""
    
    print("\n" + "=" * 80)
    print("BATCH LOAN APPLICATION EVALUATOR")
    print("=" * 80)
    
    # Load model
    print("\nLoading trained model...")
    try:
        model_data = load_trained_model()
        print(f"✓ Model loaded: {model_data['model_name']}")
    except FileNotFoundError:
        print("\n❌ Model not found!")
        print("Please train the model first:")
        print("  python loan_default_prediction_kaggle.py")
        return
    
    # Get input file
    csv_file = input("\nEnter CSV file with loan applications: ").strip()
    
    try:
        # Evaluate
        print("\nEvaluating applications...")
        results = evaluate_batch_applications(csv_file, model_data)
        
        # Generate report
        generate_evaluation_report(results)
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f"evaluation_results_{timestamp}.csv"
        save_results(results, output_file)
        
        # Show sample results
        print("\n" + "=" * 80)
        print("SAMPLE RESULTS (First 5)")
        print("=" * 80)
        
        display_cols = ['person_age', 'person_income', 'loan_amnt', 
                       'default_probability', 'decision', 'risk_level']
        available_cols = [col for col in display_cols if col in results.columns]
        
        print(results[available_cols].head().to_string(index=False))
        
    except FileNotFoundError:
        print(f"\n❌ File not found: {csv_file}")
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()