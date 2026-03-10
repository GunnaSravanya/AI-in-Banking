"""
New Loan Application Evaluator
Evaluate individual loan applications using the trained model
"""

import pickle
import pandas as pd
import numpy as np
import sys
import os

# Try to import the predictor class
try:
    from loan_default_prediction_kaggle import LoanDefaultPredictor
except ImportError:
    try:
        from loan_default_prediction import LoanDefaultPredictor
    except ImportError:
        print("Warning: Could not import LoanDefaultPredictor")
        LoanDefaultPredictor = None

def save_trained_model(predictor, filename='trained_model.pkl'):
    """Save the trained model for later use"""
    model_data = {
        'model': predictor.best_model,
        'scaler': predictor.scaler,
        'feature_names': predictor.feature_names,
        'threshold': predictor.optimal_threshold,
        'model_name': predictor.best_model_name
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✓ Model saved to: {filename}")


def load_trained_model(filename='trained_model.pkl'):
    """Load a previously trained model"""
    try:
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        
        print(f"✓ Model loaded from: {filename}")
        print(f"  Model: {model_data['model_name']}")
        print(f"  Features: {len(model_data['feature_names'])}")
        print(f"  Threshold: {model_data['threshold']:.2f}")
        
        return model_data
    except FileNotFoundError:
        print(f"❌ Model file not found: {filename}")
        print("\nPlease train the model first by running:")
        print("  python loan_default_prediction_kaggle.py")
        return None


def evaluate_application(model_data, applicant_info):
    """
    Evaluate a loan application
    
    Parameters:
    -----------
    model_data : dict
        Loaded model data containing model, scaler, features, threshold
    applicant_info : dict
        Dictionary with applicant information
        
    Returns:
    --------
    dict : Evaluation results
    """
    
    # Create DataFrame from applicant info
    applicant_df = pd.DataFrame([applicant_info])
    
    # Handle categorical variables (one-hot encoding)
    # This needs to match the training data encoding
    categorical_mappings = {
        'person_home_ownership': ['MORTGAGE', 'OTHER', 'OWN', 'RENT'],
        'loan_intent': ['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT', 
                       'MEDICAL', 'PERSONAL', 'VENTURE'],
        'loan_grade': ['A', 'B', 'C', 'D', 'E', 'F', 'G'],
        'cb_person_default_on_file': ['N', 'Y']
    }
    
    # One-hot encode categorical variables
    for col, categories in categorical_mappings.items():
        if col in applicant_df.columns:
            value = applicant_df[col].iloc[0]
            # Create dummy columns (drop first to match training)
            for cat in categories[1:]:  # Skip first category
                new_col = f"{col}_{cat}"
                applicant_df[new_col] = 1 if value == cat else 0
            # Remove original column
            applicant_df = applicant_df.drop(columns=[col])
    
    # Ensure all training features are present
    for feature in model_data['feature_names']:
        if feature not in applicant_df.columns:
            applicant_df[feature] = 0
    
    # Reorder to match training features
    applicant_df = applicant_df[model_data['feature_names']]
    
    # Scale features
    applicant_scaled = model_data['scaler'].transform(applicant_df)
    
    # Predict
    default_probability = model_data['model'].predict_proba(applicant_scaled)[0, 1]
    
    # Make decision
    if default_probability >= model_data['threshold']:
        decision = "REJECTED"
        risk_level = "HIGH RISK"
        recommendation = "Loan application should be REJECTED due to high default risk"
    else:
        decision = "APPROVED"
        risk_level = "LOW RISK"
        recommendation = "Loan application can be APPROVED"
    
    return {
        'decision': decision,
        'default_probability': float(default_probability),
        'risk_level': risk_level,
        'model_used': model_data['model_name'],
        'threshold': model_data['threshold'],
        'recommendation': recommendation
    }


def print_evaluation_result(applicant_info, result):
    """Print the evaluation result in a nice format"""
    print("\n" + "=" * 80)
    print("LOAN APPLICATION EVALUATION RESULT")
    print("=" * 80)
    
    print("\n[APPLICANT INFORMATION]")
    print(f"  Age: {applicant_info.get('person_age', 'N/A')}")
    print(f"  Income: ${applicant_info.get('person_income', 'N/A'):,}")
    print(f"  Employment Length: {applicant_info.get('person_emp_length', 'N/A')} years")
    print(f"  Home Ownership: {applicant_info.get('person_home_ownership', 'N/A')}")
    
    print(f"\n[LOAN DETAILS]")
    print(f"  Amount: ${applicant_info.get('loan_amnt', 'N/A'):,}")
    print(f"  Interest Rate: {applicant_info.get('loan_int_rate', 'N/A')}%")
    print(f"  Intent: {applicant_info.get('loan_intent', 'N/A')}")
    print(f"  Grade: {applicant_info.get('loan_grade', 'N/A')}")
    
    print(f"\n[CREDIT HISTORY]")
    print(f"  Previous Default: {applicant_info.get('cb_person_default_on_file', 'N/A')}")
    print(f"  Credit History Length: {applicant_info.get('cb_person_cred_hist_length', 'N/A')} years")
    
    print("\n" + "=" * 80)
    print("[EVALUATION RESULT]")
    print("=" * 80)
    
    print(f"\nDecision: {result['decision']}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Default Probability: {result['default_probability']:.2%}")
    print(f"\nModel Used: {result['model_used']}")
    print(f"Decision Threshold: {result['threshold']:.2f}")
    
    print(f"\n[RECOMMENDATION]")
    print(f"  {result['recommendation']}")
    
    if result['decision'] == 'REJECTED':
        print(f"\n[REASONS FOR REJECTION]")
        if result['default_probability'] > 0.7:
            print("  - Very high default risk (>70%)")
        elif result['default_probability'] > 0.5:
            print("  - High default risk (>50%)")
        else:
            print("  - Moderate-high default risk")
        
        if applicant_info.get('cb_person_default_on_file') == 'Y':
            print("  - History of previous defaults")
        if applicant_info.get('loan_grade') in ['F', 'G']:
            print("  - Low credit grade")
    
    print("\n" + "=" * 80)


def interactive_evaluation():
    """Interactive mode to evaluate loan applications"""
    
    print("\n" + "=" * 80)
    print("INTERACTIVE LOAN APPLICATION EVALUATOR")
    print("=" * 80)
    
    # Load trained model
    model_data = load_trained_model()
    
    if model_data is None:
        return
    
    print("\n[ENTER APPLICANT INFORMATION]")
    print("(Press Ctrl+C to exit)\n")
    
    while True:
        try:
            # Collect applicant information
            applicant_info = {}
            
            print("\n--- Personal Information ---")
            applicant_info['person_age'] = int(input("Age: "))
            applicant_info['person_income'] = float(input("Annual Income ($): "))
            applicant_info['person_emp_length'] = float(input("Employment Length (years): "))
            applicant_info['person_home_ownership'] = input("Home Ownership (RENT/OWN/MORTGAGE/OTHER): ").upper()
            
            print("\n--- Loan Details ---")
            applicant_info['loan_amnt'] = float(input("Loan Amount ($): "))
            applicant_info['loan_int_rate'] = float(input("Interest Rate (%): "))
            applicant_info['loan_intent'] = input("Loan Intent (PERSONAL/EDUCATION/MEDICAL/VENTURE/HOMEIMPROVEMENT/DEBTCONSOLIDATION): ").upper()
            applicant_info['loan_grade'] = input("Loan Grade (A/B/C/D/E/F/G): ").upper()
            applicant_info['loan_percent_income'] = applicant_info['loan_amnt'] / applicant_info['person_income']
            
            print("\n--- Credit History ---")
            applicant_info['cb_person_default_on_file'] = input("Previous Default on File? (Y/N): ").upper()
            applicant_info['cb_person_cred_hist_length'] = int(input("Credit History Length (years): "))
            
            # Evaluate
            result = evaluate_application(model_data, applicant_info)
            
            # Print result
            print_evaluation_result(applicant_info, result)
            
            # Ask if want to evaluate another
            another = input("\nEvaluate another application? (y/n): ").lower()
            if another != 'y':
                break
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except ValueError as e:
            print(f"\n❌ Invalid input: {e}")
            print("Please enter valid numbers for numeric fields.")
        except Exception as e:
            print(f"\n❌ Error: {e}")


def evaluate_example_applications():
    """Evaluate some example loan applications"""
    
    print("\n" + "=" * 80)
    print("EXAMPLE LOAN APPLICATIONS EVALUATION")
    print("=" * 80)
    
    # Load trained model
    model_data = load_trained_model()
    
    if model_data is None:
        return
    
    # Define example applications
    examples = [
        {
            'name': 'Low Risk - Young Professional',
            'person_age': 28,
            'person_income': 85000,
            'person_home_ownership': 'RENT',
            'person_emp_length': 5,
            'loan_intent': 'PERSONAL',
            'loan_grade': 'B',
            'loan_amnt': 10000,
            'loan_int_rate': 7.5,
            'loan_percent_income': 0.12,
            'cb_person_default_on_file': 'N',
            'cb_person_cred_hist_length': 8
        },
        {
            'name': 'Moderate Risk - Small Business Owner',
            'person_age': 35,
            'person_income': 55000,
            'person_home_ownership': 'MORTGAGE',
            'person_emp_length': 3,
            'loan_intent': 'VENTURE',
            'loan_grade': 'C',
            'loan_amnt': 25000,
            'loan_int_rate': 11.2,
            'loan_percent_income': 0.45,
            'cb_person_default_on_file': 'N',
            'cb_person_cred_hist_length': 5
        },
        {
            'name': 'High Risk - Previous Default',
            'person_age': 42,
            'person_income': 32000,
            'person_home_ownership': 'RENT',
            'person_emp_length': 1,
            'loan_intent': 'DEBTCONSOLIDATION',
            'loan_grade': 'F',
            'loan_amnt': 18000,
            'loan_int_rate': 18.5,
            'loan_percent_income': 0.56,
            'cb_person_default_on_file': 'Y',
            'cb_person_cred_hist_length': 3
        }
    ]
    
    # Evaluate each example
    for i, example in enumerate(examples, 1):
        name = example.pop('name')
        print(f"\n{'=' * 80}")
        print(f"EXAMPLE {i}: {name}")
        print(f"{'=' * 80}")
        
        result = evaluate_application(model_data, example)
        print_evaluation_result(example, result)
        
        # Re-add name for next iteration
        example['name'] = name
        
        if i < len(examples):
            input("\nPress Enter to continue to next example...")


def main():
    """Main menu"""
    print("\n" + "=" * 80)
    print("LOAN DEFAULT PREDICTION - APPLICATION EVALUATOR")
    print("=" * 80)
    
    print("\nOptions:")
    print("  1. Evaluate example applications")
    print("  2. Interactive evaluation (enter your own data)")
    print("  3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        evaluate_example_applications()
    elif choice == '2':
        interactive_evaluation()
    elif choice == '3':
        print("\nGoodbye!")
    else:
        print("\nInvalid choice!")


if __name__ == "__main__":
    main()