import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

def generate_synthetic_data(num_samples=8000):
    np.random.seed(42)
    
    # Original Features
    moisture = np.random.uniform(10, 80, num_samples) # Moisture in %
    ph = np.random.uniform(4.0, 9.0, num_samples) # pH scale
    nitrogen = np.random.uniform(0, 100, num_samples) # N in mg/kg
    phosphorus = np.random.uniform(0, 100, num_samples) # P in mg/kg
    potassium = np.random.uniform(0, 100, num_samples) # K in mg/kg
    
    # New Features
    temperature = np.random.uniform(10, 45, num_samples) # Temp in Celsius
    rainfall = np.random.uniform(0, 300, num_samples) # Rainfall in mm (mock monthly)
    ec = np.random.uniform(0.1, 3.5, num_samples) # Electrical Conductivity dS/m (Salinity)
    oc = np.random.uniform(0.1, 4.0, num_samples) # Organic Carbon %
    
    df = pd.DataFrame({
        'Moisture': moisture,
        'pH': ph,
        'Nitrogen': nitrogen,
        'Phosphorus': phosphorus,
        'Potassium': potassium,
        'Temperature': temperature,
        'Rainfall': rainfall,
        'Electrical_Conductivity': ec,
        'Organic_Carbon': oc
    })
    
    # Expanded Label Logic
    def assign_label(row):
        score = 0
        if 40 <= row['Moisture'] <= 60: score += 1
        if 6.0 <= row['pH'] <= 7.5: score += 1
        if 40 <= row['Nitrogen'] <= 80: score += 1
        if 30 <= row['Phosphorus'] <= 60: score += 1
        if 40 <= row['Potassium'] <= 80: score += 1
        if 20 <= row['Temperature'] <= 30: score += 1
        if 70 <= row['Rainfall'] <= 150: score += 1
        if 0.5 <= row['Electrical_Conductivity'] <= 1.5: score += 1
        if 1.5 <= row['Organic_Carbon'] <= 3.0: score += 1
        
        # Max score is 9
        if score >= 6:
            return 2 # 'Good'
        elif score >= 3:
            return 1 # 'Moderate'
        else:
            return 0 # 'Poor'
            
    df['Label'] = df.apply(assign_label, axis=1)
    return df

def train():
    print("Generating enhanced synthetic soil data (9 features)...")
    df = generate_synthetic_data(8000)
    
    print("Class Distribution:")
    print(df['Label'].value_counts())
    
    X = df[['Moisture', 'pH', 'Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Rainfall', 'Electrical_Conductivity', 'Organic_Carbon']]
    y = df['Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training XGBoost Classifier...")
    model = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Enhanced Model Accuracy: {acc:.4f}")
    
    # Save the model
    model_path = os.path.join(os.path.dirname(__file__), 'soil_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved successfully to {model_path}")

if __name__ == "__main__":
    train()
