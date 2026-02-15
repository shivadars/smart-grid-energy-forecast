import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# Load Model
print("Loading model...")
try:
    model_pipeline = joblib.load('best_model.pkl')
except:
    print("Error: best_model.pkl not found.")
    exit()

# Load Data
print("Loading data...")
try:
    df = pd.read_csv('voltedge_energy_usage.csv')
except:
    print("Error: CSV not found.")
    exit()

# Preprocess
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)
df = df.fillna(method='ffill')

df['Hour'] = df['Timestamp'].dt.hour
df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
df['Month'] = df['Timestamp'].dt.month
df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

df['Lag_1'] = df['Energy_Demand_MW'].shift(1)
df['Lag_24'] = df['Energy_Demand_MW'].shift(24)
df['Lag_168'] = df['Energy_Demand_MW'].shift(168)
df = df.dropna().reset_index(drop=True)

# Split (80/20)
split_index = int(len(df) * 0.8)

# MATCH FEATURES FROM TRAIN_MODEL.PY
features = ['Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'Lag_1', 'Lag_24', 'Lag_168', 
            'Outdoor_Temp', 'Humidity', 'Wind_Speed', 'Solar_Radiation', 'Is_Holiday', 
            'Industrial_Zone_Activity', 'Residential_Occupancy_Index', 'Cloud_Cover', 'Electricity_Price', 'Grid_Maintenance_Flag']

# Check for missing columns (just in case)
missing = [c for c in features if c not in df.columns]
if missing:
    print(f"Missing columns: {missing}")
    exit()

X = df[features]
y = df['Energy_Demand_MW']

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 1. Bias-Variance Metrics
y_train_pred = model_pipeline.predict(X_train)
y_test_pred = model_pipeline.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"Train RMSE: {train_rmse:.2f} MW")
print(f"Test RMSE:  {test_rmse:.2f} MW")

# 2. Single Prediction Explanation
print("\n--- SINGLE PREDICTION EXPLANATION ---")
idx = 0
instance = X_test.iloc[[idx]]
print(f"Prediction for row: {split_index+idx}")

try:
    # Get Steps
    step_model = model_pipeline.named_steps['model']
    step_scaler = model_pipeline.named_steps['scaler']
    
    # Handle GridSearchCV
    if hasattr(step_model, 'best_estimator_'):
        linear_model = step_model.best_estimator_
    else:
        linear_model = step_model
    
    # Check for Polynomial
    is_poly = 'poly' in model_pipeline.named_steps
    
    # 1. Scale
    instance_scaled = step_scaler.transform(instance)
    
    # 2. Poly Transform (if exists)
    if is_poly:
        step_poly = model_pipeline.named_steps['poly']
        instance_transformed = step_poly.transform(instance_scaled)
        print("Model is Polynomial. Features expanded.")
        feature_names_transformed = step_poly.get_feature_names_out(features)
    else:
        instance_transformed = instance_scaled
        feature_names_transformed = features

    # 3. Coefficients Calculation
    coeffs = linear_model.coef_
    intercept = linear_model.intercept_
    
    # Element-wise multiplication
    contributions = coeffs * instance_transformed[0]
    
    # Sort top 10 impactful features
    top_indices = np.argsort(np.abs(contributions))[-10:]
    top_names = [feature_names_transformed[i] for i in top_indices]
    top_values = [contributions[i] for i in top_indices]
    
    print("\nTop 10 Contributing Features:")
    for name, val in zip(top_names, top_values):
        print(f"{name}: {val:.2f}")

    print(f"\nIntercept (Base): {intercept:.2f}")
    print(f"Final Prediction: {intercept + np.sum(contributions):.2f}")
    
    # Simple Plot
    plt.figure(figsize=(10, 6))
    colors = ['green' if x > 0 else 'red' for x in top_values]
    plt.barh(top_names, top_values, color=colors)
    plt.title(f"Top 10 Feature Impacts (Base: {intercept:.0f} MW)")
    plt.xlabel("Impact (MW)")
    plt.tight_layout()
    plt.savefig("single_prediction_explanation.png")
    print("\nExplanation chart saved to 'single_prediction_explanation.png'")

except Exception as e:
    print(f"Failed: {e}")
