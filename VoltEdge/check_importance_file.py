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
        
    if hasattr(linear_model, 'coef_'):
        coeffs = linear_model.coef_
        feature_names = features
        
        # If Polynomial, get expanded names
        is_poly = False
        if 'poly' in model_pipeline.named_steps:
            poly = model_pipeline.named_steps['poly']
            try:
                feature_names = poly.get_feature_names_out(features)
                is_poly = True
            except:
                print("Could not get feature names out. Versions might differ.")
                feature_names = [f"Feature_{i}" for i in range(len(coeffs))]
            
        # Create DataFrame
        importance = pd.DataFrame({'Feature': feature_names, 'Weight': coeffs})
        importance['AbsWeight'] = importance['Weight'].abs()
        
        top_10 = importance.sort_values('AbsWeight', ascending=False).head(15)
        
        with open('importance.txt', 'w') as f:
            f.write(top_10.to_string(index=False))
            
        print("Written to importance.txt")

except Exception as e:
    with open('importance.txt', 'w') as f:
        f.write(f"Error: {e}")
    print(f"Error: {e}")
