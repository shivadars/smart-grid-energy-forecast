import pandas as pd
try:
    df = pd.read_csv('voltedge_energy_usage.csv', nrows=1)
    for col in df.columns:
        print(col)
except Exception as e:
    print(e)
