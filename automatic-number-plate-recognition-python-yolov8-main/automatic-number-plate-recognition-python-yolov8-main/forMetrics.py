import pandas as pd
df = pd.read_csv('test_interpolated.csv')
print(f"Total rows: {len(df)}")
print(f"Unique vehicles: {df['car_id'].nunique()}")
print(f"Unique plates detected: {df['license_number'].nunique()}")