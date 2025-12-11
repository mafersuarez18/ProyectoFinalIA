import pandas as pd
import sys

try:
    df = pd.read_excel('Dataset/0.xlsx')
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head().to_string())
    print(f"\nUnique values per column:")
    for col in df.columns:
        print(f"\n{col}:")
        unique = df[col].dropna().unique()
        if len(unique) <= 20:
            for val in unique:
                print(f"  - {val}")
        else:
            print(f"  ({len(unique)} unique values, showing first 10)")
            for val in unique[:10]:
                print(f"  - {val}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

