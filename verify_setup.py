#!/usr/bin/env python3
"""
Setup Verification Script
Run this to verify your environment is ready for the Loan Default Prediction system
"""

import sys

print("=" * 80)
print("🔍 LOAN DEFAULT PREDICTION SYSTEM - SETUP VERIFICATION")
print("=" * 80)

# Check Python version
print("\n1️⃣ Checking Python Version...")
python_version = sys.version_info
if python_version >= (3, 8):
    print(f"   ✅ Python {python_version.major}.{python_version.minor}.{python_version.micro} (OK)")
else:
    print(f"   ❌ Python {python_version.major}.{python_version.minor}.{python_version.micro} (Need 3.8+)")
    sys.exit(1)

# Check required packages
print("\n2️⃣ Checking Required Packages...")
required_packages = {
    'numpy': 'NumPy',
    'pandas': 'Pandas',
    'sklearn': 'Scikit-learn',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn',
    'datasets': 'Hugging Face Datasets',
}

missing_packages = []
installed_packages = []

for module_name, display_name in required_packages.items():
    try:
        if module_name == 'sklearn':
            import sklearn
            version = sklearn.__version__
        else:
            module = __import__(module_name)
            version = getattr(module, '__version__', 'unknown')
        
        print(f"   ✅ {display_name:25} v{version}")
        installed_packages.append(display_name)
    except ImportError:
        print(f"   ❌ {display_name:25} NOT INSTALLED")
        missing_packages.append(module_name)

# Check optional packages
print("\n3️⃣ Checking Optional Packages...")
optional_packages = {
    'xgboost': 'XGBoost',
    'imblearn': 'Imbalanced-learn',
    'jupyter': 'Jupyter'
}

for module_name, display_name in optional_packages.items():
    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"   ✅ {display_name:25} v{version}")
    except ImportError:
        print(f"   ⚠️  {display_name:25} not installed (optional)")

# Check internet connectivity
print("\n4️⃣ Checking Internet Connectivity...")
try:
    import urllib.request
    urllib.request.urlopen('https://www.google.com', timeout=3)
    print("   ✅ Internet connection OK")
    can_download = True
except:
    print("   ⚠️  No internet connection (needed for Hugging Face dataset)")
    can_download = False

# Check Hugging Face access
print("\n5️⃣ Checking Hugging Face Access...")
if can_download:
    try:
        import datasets
        print("   ✅ Hugging Face Datasets library ready")
        
        # Try to access the dataset metadata (without downloading)
        try:
            from huggingface_hub import dataset_info
            print("   ✅ Can access Hugging Face Hub")
        except:
            print("   ⚠️  HuggingFace Hub access uncertain (might work anyway)")
            
    except ImportError:
        print("   ❌ datasets package not installed")
        missing_packages.append('datasets')
else:
    print("   ⚠️  Cannot verify (no internet)")

# Summary
print("\n" + "=" * 80)
print("📊 VERIFICATION SUMMARY")
print("=" * 80)

if missing_packages:
    print("\n❌ SETUP INCOMPLETE\n")
    print("Missing required packages:")
    for pkg in missing_packages:
        print(f"   • {pkg}")
    
    print("\n💡 To install missing packages, run:")
    print(f"   pip install {' '.join(missing_packages)}")
    print("\n   OR install everything:")
    print("   pip install -r requirements.txt")
    
    sys.exit(1)
else:
    print("\n✅ ALL REQUIRED PACKAGES INSTALLED!\n")
    
    if not can_download:
        print("⚠️  Warning: No internet connection detected")
        print("   You'll need internet to download the Hugging Face dataset")
    
    print("\n🚀 You're ready to run the Loan Default Prediction system!")
    print("\n   To get started, run:")
    print("   python loan_default_prediction.py")
    print("\n   Or for interactive mode:")
    print("   python interactive_loan_evaluator.py")
    print("\n   Or use Jupyter:")
    print("   jupyter notebook loan_default_notebook.ipynb")

print("\n" + "=" * 80)
print("✅ Verification Complete")
print("=" * 80 + "\n")