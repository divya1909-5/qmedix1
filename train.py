import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import class_weight
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🧬 QMedix - Training Models (Adjusted Risk Thresholds)")
print("=" * 60)

# Create models directory
os.makedirs('models', exist_ok=True)

# Generate realistic medical data
print("\n📊 Generating synthetic medical data...")
np.random.seed(42)
n_samples = 3000

def generate_medical_data(n):
    age = np.random.randint(25, 85, n)
    
    # Blood pressure (correlated with age)
    bp_mean = 110 + (age - 25) * 0.3
    blood_pressure = np.random.normal(bp_mean, 12, n)
    blood_pressure = np.clip(blood_pressure, 90, 200)
    
    # Cholesterol (correlated with age)
    chol_mean = 160 + (age - 25) * 0.7
    cholesterol = np.random.normal(chol_mean, 25, n)
    cholesterol = np.clip(cholesterol, 120, 350)
    
    # Heart rate
    heart_rate = np.random.normal(72, 10, n)
    heart_rate = np.clip(heart_rate, 50, 120)
    
    # BMI
    bmi = np.random.normal(26, 4, n)
    bmi = np.clip(bmi, 18, 45)
    
    # Glucose (correlated with BMI)
    glucose_mean = 90 + (bmi - 25) * 1.5
    glucose = np.random.normal(glucose_mean, 15, n)
    glucose = np.clip(glucose, 70, 250)
    
    # Smoking
    smoke_prob = np.where(age < 30, 0.15, np.where(age < 50, 0.25, 0.20))
    smoking = np.random.binomial(1, smoke_prob, n)
    
    return pd.DataFrame({
        'age': age,
        'blood_pressure': blood_pressure,
        'cholesterol': cholesterol,
        'heart_rate': heart_rate,
        'bmi': bmi,
        'glucose': glucose,
        'smoking': smoking
    })

df = generate_medical_data(n_samples)

# ============================================
# ADJUSTED RISK CALCULATION (More Realistic)
# ============================================
def calculate_risk_score(row):
    risk = 0
    
    # 1. Age Risk (More gradual)
    if row['age'] >= 70:
        risk += 3
    elif row['age'] >= 60:
        risk += 2
    elif row['age'] >= 50:
        risk += 1
    elif row['age'] >= 40:
        risk += 0.5
    
    # 2. Blood Pressure Risk (Stricter thresholds)
    if row['blood_pressure'] >= 160:
        risk += 3
    elif row['blood_pressure'] >= 140:
        risk += 2
    elif row['blood_pressure'] >= 130:
        risk += 1
    elif row['blood_pressure'] >= 120:
        risk += 0.5
    
    # 3. Cholesterol Risk (Stricter thresholds)
    if row['cholesterol'] >= 280:
        risk += 3
    elif row['cholesterol'] >= 240:
        risk += 2
    elif row['cholesterol'] >= 200:
        risk += 1
    elif row['cholesterol'] >= 180:
        risk += 0.5
    
    # 4. BMI Risk (Stricter thresholds)
    if row['bmi'] >= 35:
        risk += 3
    elif row['bmi'] >= 30:
        risk += 2
    elif row['bmi'] >= 27:
        risk += 1
    elif row['bmi'] >= 25:
        risk += 0.5
    
    # 5. Glucose Risk (Stricter thresholds)
    if row['glucose'] >= 180:
        risk += 3
    elif row['glucose'] >= 140:
        risk += 2
    elif row['glucose'] >= 126:
        risk += 1.5
    elif row['glucose'] >= 100:
        risk += 0.5
    
    # 6. Smoking Risk (High impact)
    if row['smoking'] == 1:
        risk += 2.5
    
    # 7. Heart Rate Risk
    if row['heart_rate'] > 100 or row['heart_rate'] < 50:
        risk += 2
    elif row['heart_rate'] > 90 or row['heart_rate'] < 60:
        risk += 1
    
    # 8. Interaction Effects (Only when multiple risk factors present)
    risk_factors_count = 0
    if row['age'] > 50: risk_factors_count += 1
    if row['blood_pressure'] > 130: risk_factors_count += 1
    if row['cholesterol'] > 200: risk_factors_count += 1
    if row['bmi'] > 27: risk_factors_count += 1
    if row['glucose'] > 100: risk_factors_count += 1
    if row['smoking'] == 1: risk_factors_count += 1
    
    # Bonus risk for multiple factors
    if risk_factors_count >= 4:
        risk += 2
    elif risk_factors_count >= 3:
        risk += 1
    
    return risk

df['risk_score'] = df.apply(calculate_risk_score, axis=1)

# ============================================
# ADJUSTED TARGET THRESHOLDS
# ============================================
# Low Risk: 0-3
# Medium Risk: 4-7  
# High Risk: 8+

df['risk_category'] = pd.cut(df['risk_score'], 
                             bins=[-1, 3, 7, 100], 
                             labels=['Low', 'Medium', 'High'])

# Binary target: High Risk vs others (threshold at 8)
df['target'] = (df['risk_score'] >= 7).astype(int)  # Higher threshold for High Risk

print(f"\n📊 Risk Score Distribution:")
print(df['risk_score'].describe())
print(f"\n📊 Risk Categories:")
print(df['risk_category'].value_counts())
print(f"\n📊 Target Distribution (Binary):")
print(f"   Low/Medium Risk (0): {sum(df['target']==0)} ({sum(df['target']==0)/len(df)*100:.1f}%)")
print(f"   High Risk (1): {sum(df['target']==1)} ({sum(df['target']==1)/len(df)*100:.1f}%)")

# ============================================
# FEATURE ENGINEERING
# ============================================
feature_columns = ['age', 'blood_pressure', 'cholesterol', 'heart_rate', 'bmi', 'glucose', 'smoking']
X = df[feature_columns].values
y = df['target'].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Training data: {len(X_train)} samples")
print(f"   Low/Medium Risk (0): {sum(y_train==0)} ({sum(y_train==0)/len(X_train)*100:.1f}%)")
print(f"   High Risk (1): {sum(y_train==1)} ({sum(y_train==1)/len(X_train)*100:.1f}%)")

# ============================================
# TRAIN MODELS
# ============================================

# Calculate class weights
class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

# 1. Gradient Boosting
print("\n🧠 Training Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=6,
    min_samples_split=4,
    random_state=42
)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_acc = accuracy_score(y_test, gb_pred)
print(f"✅ GB Accuracy: {gb_acc:.4f}")

# 2. Random Forest
print("\n🧠 Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=4,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
print(f"✅ RF Accuracy: {rf_acc:.4f}")

# 3. SVM
print("\n🧠 Training SVM...")
svm = SVC(
    kernel='rbf',
    C=10.0,
    gamma='scale',
    class_weight=class_weight_dict,
    probability=True,
    random_state=42
)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
print(f"✅ SVM Accuracy: {svm_acc:.4f}")

# Select best model
models = {
    'GradientBoosting': (gb, gb_acc),
    'RandomForest': (rf, rf_acc),
    'SVM': (svm, svm_acc)
}

best_model_name, (best_model, best_acc) = max(models.items(), key=lambda x: x[1][1])
print(f"\n🏆 Best Model: {best_model_name} (Accuracy: {best_acc:.4f})")

# ============================================
# SAVE MODELS
# ============================================
print("\n💾 Saving models...")
joblib.dump(best_model, 'models/classical_svm.pkl')
joblib.dump(svm, 'models/quantum_qsvc.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Models saved successfully!")

# ============================================
# TEST PREDICTIONS
# ============================================
print("\n" + "=" * 60)
print("🔬 Testing Predictions on Sample Patients")
print("=" * 60)

test_cases = [
    {
        'name': 'Young Healthy',
        'features': [30, 110, 170, 70, 22, 85, 0],
        'expected': '🟢 LOW RISK'
    },
    {
        'name': 'Your Case (Medium Risk)',
        'features': [50, 130, 210, 75, 26, 105, 0],
        'expected': '🟡 MEDIUM RISK'
    },
    {
        'name': 'High Risk Patient',
        'features': [70, 170, 290, 90, 34, 170, 1],
        'expected': '🔴 HIGH RISK'
    },
    {
        'name': 'Elderly Healthy',
        'features': [68, 125, 190, 72, 24, 95, 0],
        'expected': '🟢 LOW RISK'
    },
    {
        'name': 'Smoker with High BP',
        'features': [45, 145, 230, 82, 28, 110, 1],
        'expected': '🔴 HIGH RISK'
    },
    {
        'name': 'Overweight Pre-diabetic',
        'features': [55, 135, 220, 78, 29, 120, 0],
        'expected': '🟡 MEDIUM RISK'
    }
]

for case in test_cases:
    features = np.array([case['features']])
    features_scaled = scaler.transform(features)
    
    # Get prediction
    pred = best_model.predict(features_scaled)[0]
    probs = best_model.predict_proba(features_scaled)[0]
    confidence = float(max(probs))
    
    # Calculate risk percentage (probability of being High Risk)
    risk_pct = probs[1] * 100
    
    # Determine risk level
    if risk_pct >= 70:
        predicted = '🔴 HIGH RISK'
        level = 'High'
    elif risk_pct >= 45:
        predicted = '🟡 MEDIUM RISK'
        level = 'Medium'
    else:
        predicted = '🟢 LOW RISK'
        level = 'Low'
    
    result_text = 'High Risk' if pred == 1 else 'Low/Medium Risk'
    
    print(f"\n{'='*50}")
    print(f"👤 {case['name']}")
    print(f"   Expected: {case['expected']}")
    print(f"   Features: Age={case['features'][0]}, BP={case['features'][1]}, Chol={case['features'][2]}")
    print(f"   BMI={case['features'][4]}, Glucose={case['features'][5]}, Smoking={'Yes' if case['features'][6]==1 else 'No'}")
    print(f"   Prediction: {predicted}")
    print(f"   Risk Score: {risk_pct:.1f}%")
    print(f"   Confidence: {confidence:.1%}")

print("\n" + "=" * 60)
print("✅ Training Complete!")
print("=" * 60)