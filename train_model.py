import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# 1. DATA PREPROCESSING
print("Loading data...")
df = pd.read_csv('voltedge_energy_usage.csv')

# Convert Timestamp
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Sort chronologically
df = df.sort_values('Timestamp').reset_index(drop=True)

# Handle missing values (forward fill)
df = df.fillna(method='ffill')

# 2. FEATURE ENGINEERING
print("Feature Engineering...")
df['Hour'] = df['Timestamp'].dt.hour
df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
df['Month'] = df['Timestamp'].dt.month
df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

# Lag features
df['Lag_1'] = df['Energy_Demand_MW'].shift(1)
df['Lag_24'] = df['Energy_Demand_MW'].shift(24)
df['Lag_168'] = df['Energy_Demand_MW'].shift(168)

# Drop rows with NA after shifting
df = df.dropna()

# Select features and target
# Select features and target
features = ['Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'Lag_1', 'Lag_24', 'Lag_168', 
            'Outdoor_Temp', 'Humidity', 'Wind_Speed', 'Solar_Radiation', 'Is_Holiday', 
            'Industrial_Zone_Activity', 'Residential_Occupancy_Index', 'Cloud_Cover', 'Electricity_Price', 'Grid_Maintenance_Flag']
target = 'Energy_Demand_MW'

X = df[features]
y = df[target]

# 3. TRAIN-TEST SPLIT
print("Splitting data...")
split_index = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# 4. MODELING
print("Training models...")

models = {
    'Linear Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ]),
    'Polynomial Regression (deg 2)': Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2)),
        ('model', LinearRegression())
    ]),
    'Ridge Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', GridSearchCV(Ridge(), param_grid={'alpha': [0.1, 1.0, 10.0]}, cv=TimeSeriesSplit(n_splits=5)))
    ]),
    'Lasso Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', GridSearchCV(Lasso(), param_grid={'alpha': [0.1, 1.0, 10.0]}, cv=TimeSeriesSplit(n_splits=5)))
    ])
}

results = {}
best_model = None
best_r2 = -float('inf')
best_model_name = ""

for name, pipeline in models.items():
    print(f"Training {name}...")
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'RMSE': rmse, 'R2': r2}
    
    print(f"{name} - RMSE: {rmse:.4f}, R2: {r2:.4f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = pipeline
        best_model_name = name

print("\nModel Comparison:")
print(pd.DataFrame(results).T)

# 5. MODEL DIAGNOSTICS (Best Model)
print(f"\nBest Model: {best_model_name}")
y_pred_best = best_model.predict(X_test)
residuals = y_test - y_pred_best

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(y_pred_best, residuals, alpha=0.5)
plt.xlabel("Predictions")
plt.ylabel("Residuals")
plt.title("Residuals vs Predictions")
plt.axhline(y=0, color='r', linestyle='--')

plt.subplot(1, 2, 2)
sns.histplot(residuals, kde=True)
plt.title("Histogram of Residuals")
plt.savefig("residuals_plot.png")
print("Diagnostics plot saved as residuals_plot.png")

# 6. BIAS-VARIANCE CHECK
y_train_pred = best_model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = results[best_model_name]['RMSE']

print(f"\nBias-Variance Check:")
print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
if train_rmse < test_rmse * 0.8: # Heuristic
    print("Potential Overfitting (Test RMSE significantly higher)")
else:
    print("Model seems balanced (Train/Test RMSE comparable)")

# 7. SHAP EXPLAINABILITY
print("\nGenerating SHAP plots...")
# Use Linear Regression part of the best model (or just train a simple one for SHAP if best is complex pipeline)
# SHAP KernelExplainer is slow for large data. LinearExplainer is fast for Linear Models.
# Extract the linear model from pipeline
try:
    if 'poly' in best_model.named_steps:
        # Polynomial is hard to explain directly with LinearExplainer on raw features
        # We'll skip SHAP for Poly or use a sample
        print("Skipping SHAP for Polynomial (complexity)")
    else:
        # For Linear/Ridge/Lasso
        if isinstance(best_model.named_steps['model'], GridSearchCV):
            model_step = best_model.named_steps['model'].best_estimator_
        else:
            model_step = best_model.named_steps['model']
            
        scaler = best_model.named_steps['scaler']
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        explainer = shap.LinearExplainer(model_step, X_train_scaled)
        shap_values = explainer.shap_values(X_test_scaled)
        
        plt.figure()
        shap.summary_plot(shap_values, X_test_scaled, feature_names=features, show=False)
        plt.savefig("shap_summary.png")
        print("SHAP summary plot saved as shap_summary.png")
except Exception as e:
    print(f"SHAP generation failed: {e}")

# 8. SAVE BEST MODEL
joblib.dump(best_model, 'best_model.pkl')
print("Best model saved as best_model.pkl")

# Save sample data for App
X_test.head().to_csv('sample_input.csv', index=False)
print("Saved sample inputs for testing.")
