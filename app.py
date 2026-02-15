import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Smart Grid Energy Demand Forecasting", layout="wide")

st.title(" Smart Grid Energy Demand Forecasting")
st.markdown("""
This app predicts hourly **Energy Demand (MW)** based on historical patterns and weather conditions.
Upload a CSV file or use the sample data to see predictions.
""")

# Load Model
# Removed cache to ensure reloading during development
def load_model():
    return joblib.load('best_model.pkl')

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Sidebar Navigation
page = st.sidebar.radio("Go to", ["Prediction Dashboard", "Model Diagnostics", "Prediction Explanation"])

if page == "Prediction Dashboard":
    # Sidebar Parameters (Only show on Dashboard)
    st.sidebar.header("Simulation Parameters")
    temp_increase = st.sidebar.slider("Increase Outdoor Temperature (°C)", 0, 10, 0, 1)
    ind_increase = st.sidebar.slider("Increase Industrial Activity Index", 0, 50, 0, 5)
    solar_increase = st.sidebar.slider("Increase Solar Radiation (W/m²)", 0, 200, 0, 10)

    # File Uploader
    uploaded_file = st.file_uploader("Upload CSV (must contain 'Timestamp' and 'Outdoor_Temp')", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Using sample test data (first 100 rows of test set)")
        try:
            # Load exactly 192 hours (168h history + 24h forecast) to get exactly 24 rows of output
            df = pd.read_csv('voltedge_energy_usage.csv').tail(192).reset_index(drop=True) 
        except:
            st.error("Could not load default dataset. Please upload a file.")
            st.stop()

    # Preprocessing function (must match train_model.py)
    def preprocess_and_predict(input_df, temp_adjust=0, ind_adjust=0, solar_adjust=0):
        # Copy to avoid modifying original
        data = input_df.copy()
        
        # Ensure Timestamp
        if 'Timestamp' in data.columns:
            data['Timestamp'] = pd.to_datetime(data['Timestamp'])
            data = data.sort_values('Timestamp')
        
        # Feature Engineering
        data['Hour'] = data['Timestamp'].dt.hour
        data['DayOfWeek'] = data['Timestamp'].dt.dayofweek
        data['Month'] = data['Timestamp'].dt.month
        data['IsWeekend'] = data['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
        
        # Lag Features
        if 'Energy_Demand_MW' in data.columns:
            data['Lag_1'] = data['Energy_Demand_MW'].shift(1)
            data['Lag_24'] = data['Energy_Demand_MW'].shift(24)
            data['Lag_168'] = data['Energy_Demand_MW'].shift(168)
        else:
            st.warning("Energy_Demand_MW column missing for lag creation. Lags will be NaN mostly.")
            data['Lag_1'] = float('nan') 
            data['Lag_24'] = float('nan')
            data['Lag_168'] = float('nan')

        # Apply Simulations
        if 'Outdoor_Temp' in data.columns:
            data['Outdoor_Temp'] = data['Outdoor_Temp'] + temp_adjust
        
        if 'Industrial_Zone_Activity' in data.columns:
            data['Industrial_Zone_Activity'] = data['Industrial_Zone_Activity'] + ind_adjust

        if 'Solar_Radiation' in data.columns:
            data['Solar_Radiation'] = data['Solar_Radiation'] + solar_adjust

        # Drop rows where we can't make features (first 168 hours usually)
        data_clean = data.dropna().reset_index(drop=True)
        
        if len(data_clean) == 0:
            return None, None
        
        # MUST MATCH TRAIN_MODEL FEATURES
        features = ['Hour', 'DayOfWeek', 'Month', 'IsWeekend', 'Lag_1', 'Lag_24', 'Lag_168', 
                    'Outdoor_Temp', 'Humidity', 'Wind_Speed', 'Solar_Radiation', 'Is_Holiday', 
                    'Industrial_Zone_Activity', 'Residential_Occupancy_Index', 'Cloud_Cover', 'Electricity_Price', 'Grid_Maintenance_Flag']
        
        # Check if all features exist
        missing_cols = [col for col in features if col not in data_clean.columns]
        if missing_cols:
            st.error(f"Missing columns in input data: {missing_cols}")
            return None, None

        X = data_clean[features]
        
        predictions = model.predict(X)
        
        # Add predictions back to dataframe
        data_clean['Predicted_Demand_MW'] = predictions
        
        return data_clean, X

    # Run Prediction
    if st.button("Predict"):
        with st.spinner("Processing..."):
            # 1. Baseline Prediction (No changes)
            baseline_df, _ = preprocess_and_predict(df, temp_adjust=0, ind_adjust=0, solar_adjust=0)
            
            # 2. Simulated Prediction (With User Changes)
            simulated_df, _ = preprocess_and_predict(df, temp_adjust=temp_increase, ind_adjust=ind_increase, solar_adjust=solar_increase)
            
            if simulated_df is None or len(simulated_df) == 0:
                st.error("Not enough data to generate features (Need at least 168 hours history/rows for lags).")
            else:
                st.subheader("Prediction Results")
                
                # Metrics (Simulated)
                if 'Predicted_Demand_MW' in simulated_df.columns:
                    avg_pred = simulated_df['Predicted_Demand_MW'].mean()
                    peak_pred = simulated_df['Predicted_Demand_MW'].max()
                    min_pred = simulated_df['Predicted_Demand_MW'].min()
                    
                    # Calculate Difference from Baseline
                    if baseline_df is not None:
                        base_avg = baseline_df['Predicted_Demand_MW'].mean()
                        diff = avg_pred - base_avg
                        delta_color = "normal" if diff == 0 else ("inverse" if diff > 0 else "normal") 
                    else:
                        diff = 0

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Average Demand", f"{avg_pred:.2f} MW", f"{diff:+.2f} MW")
                    col2.metric("Peak Demand", f"{peak_pred:.2f} MW")
                    col3.metric("Minimum Demand", f"{min_pred:.2f} MW")

                # Comparison Chart
                st.subheader("Scenario Comparison: Baseline vs Simulated")
                
                # Prepare Chart Data
                chart_data = pd.DataFrame(index=simulated_df['Timestamp'])
                chart_data['Baseline Forecast'] = baseline_df['Predicted_Demand_MW'].values
                chart_data['Simulated Forecast'] = simulated_df['Predicted_Demand_MW'].values
                
                # Add Actual if available
                if 'Energy_Demand_MW' in simulated_df.columns:
                    chart_data['Actual Demand'] = simulated_df['Energy_Demand_MW'].values
                
                st.line_chart(chart_data)
                
                # Data Table (Expander)
                st.dataframe(simulated_df[['Timestamp', 'Outdoor_Temp', 'Predicted_Demand_MW']])

elif page == "Model Diagnostics":
    st.header("Model Diagnostics")
    st.markdown("These plots check for regression assumptions (Homoscedasticity, Normality of residuals).")
    
    import os
    if os.path.exists("residuals_plot.png"):
        st.image("residuals_plot.png", caption="Residuals vs Predictions & Histogram of Residuals", use_column_width=True)
    else:
        st.info("Diagnostic plots not found. Run `train_model.py` to generate them.")
    
    if os.path.exists("shap_summary.png"):
        st.markdown("### SHAP Feature Importance")
        st.image("shap_summary.png", caption="SHAP Summary Plot", use_column_width=True)

elif page == "Prediction Explanation":
    st.header("Single Prediction Explanation")
    st.markdown("This chart explains **why** the model made a specific prediction for a test sample.")
    
    import os
    if os.path.exists("single_prediction_explanation.png"):
        st.image("single_prediction_explanation.png", caption="Feature Contributions (Example)", use_column_width=True)
        st.markdown("""
        **How to read this:**
        - **Green Bars**: Features that pushed the predicted demand **HIGHER**.
        - **Red Bars**: Features that pushed the predicted demand **LOWER**.
        - **Base Value**: The average demand. The bars add/subtract from this to get the final prediction.
        """)
    else:
        st.info("Explanation plot not found. Run `explain_single_prediction.py` to generate it.")


# Model Diagnostics Section


