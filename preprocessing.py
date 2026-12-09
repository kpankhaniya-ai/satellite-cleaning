
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("satellite.csv")

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.fillna(df.mean(numeric_only=True))

# Select numerical features
data = df.select_dtypes(include="number")

# Normalize data
scaler = MinMaxScaler()
data = pd.DataFrame(
    scaler.fit_transform(data),
    columns=data.columns
)

print("Cleaned Satellite Data:")
print(data)

data.to_csv("cleaned_satellite.csv", index=False)

print("Satellite Data Cleaning Completed")
