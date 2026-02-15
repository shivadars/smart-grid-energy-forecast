import joblib
import pandas as pd
import numpy as np

# Load Model
try:
    model_pipeline = joblib.load('best_model.pkl')
    step_model = model_pipeline.named_steps['model']
    
    if hasattr(step_model, 'best_estimator_'):
        linear_model = step_model.best_estimator_
    else:
        linear_model = step_model
    
    # Get feature names (Linear model coefficients)
    # Note: If polynomial, this is harder to map back to original features directly
    # But let's check coefficients magnitude
    
    if hasattr(linear_model, 'coef_'):
        print("\n--- Model Coefficients (Importance) ---")
        coeffs = linear_model.coef_
        
        # We need feature names. 
        # From train_model.py:
        features = ['Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'Lag_1', 'Lag_24', 'Lag_168', 
                    'Outdoor_Temp', 'Humidity', 'Wind_Speed', 'Solar_Radiation', 'Is_Holiday', 
                    'Industrial_Zone_Activity', 'Residential_Occupancy_Index', 'Cloud_Cover', 'Electricity_Price', 'Grid_Maintenance_Flag']
        
        # Check if Polynomial was used
        if 'poly' in model_pipeline.named_steps:
             print("Model uses Polynomial Features. Showing top expanded features:")
             # We won't map perfectly in this simple script, but let's see raw values
             print(f"Total Coefficients: {len(coeffs)}")
             print(f"Top 5 Absolute Coefficients:")
             indices = np.argsort(np.abs(coeffs))[-5:]
             for i in indices:
                 print(f"Index {i}: {coeffs[i]:.4f}")
        else:
             # Standard Linear/Ridge/Lasso
             importance = pd.DataFrame({'Feature': features, 'Weight': coeffs})
             importance['AbsWeight'] = importance['Weight'].abs()
             print(importance.sort_values('AbsWeight', ascending=False).head(10))

except Exception as e:
    print(f"Error: {e}")
