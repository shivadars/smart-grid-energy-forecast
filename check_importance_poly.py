import joblib
import pandas as pd
import numpy as np

# Load Model
try:
    model_pipeline = joblib.load('best_model.pkl')
    
    # Original Features (Must match train_model.py order)
    features = ['Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'Lag_1', 'Lag_24', 'Lag_168', 
                'Outdoor_Temp', 'Humidity', 'Wind_Speed', 'Solar_Radiation', 'Is_Holiday', 
                'Industrial_Zone_Activity', 'Residential_Occupancy_Index', 'Cloud_Cover', 'Electricity_Price', 'Grid_Maintenance_Flag']
    
    step_model = model_pipeline.named_steps['model']
    
    if hasattr(step_model, 'best_estimator_'):
        linear_model = step_model.best_estimator_
    else:
        linear_model = step_model
        
    coeffs = linear_model.coef_
    
    feature_names = features
    
    # If Polynomial, get expanded names
    if 'poly' in model_pipeline.named_steps:
        poly = model_pipeline.named_steps['poly']
        feature_names = poly.get_feature_names_out(features)
        
    # Create DataFrame
    importance = pd.DataFrame({'Feature': feature_names, 'Weight': coeffs})
    importance['AbsWeight'] = importance['Weight'].abs()
    
    print("\n--- Top 10 Most Important Features ---")
    print(importance.sort_values('AbsWeight', ascending=False).head(10).to_string(index=False))

except Exception as e:
    print(f"Error: {e}")
