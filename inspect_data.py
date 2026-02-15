import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

try:
    df = pd.read_csv('voltedge_energy_usage.csv')
    print("COLUMNS_START")
    for col in df.columns:
        print(col)
    print("COLUMNS_END")
    print("HEAD_START")
    print(df.head().to_string())
    print("HEAD_END")
    print("\nINFO_START")
    df.info()
    print("INFO_END")
except Exception as e:
    print(f"Error reading CSV: {e}")
