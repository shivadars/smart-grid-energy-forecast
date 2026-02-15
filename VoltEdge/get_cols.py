import pandas as pd
try:
    df = pd.read_csv('voltedge_energy_usage.csv', nrows=1)
    print(list(df.columns))
except Exception as e:
    print(e)
