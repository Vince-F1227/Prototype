
import pandas as pd

# LOAD ORIGINAL DATASET
dataset_path = "dataset/raw/Crop_Dataset.csv"
df = pd.read_csv(dataset_path)

# ENVIRONMENTAL FEATURES
features = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]

print("\nENVIRONMENTAL DATA ANALYSIS")

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df[features].describe().round(2))

# Minimum and maximum values
print("\nMINIMUM AND MAXIMUM VALUES")

for column in features:
    print(
        f"{column}: Minimum = {df[column].min()}, "
        f"Maximum = {df[column].max()}"
    )

# Check for negative values
print("\nNEGATIVE VALUES")

for column in features:
    count = (df[column] < 0).sum()
    print(f"{column}: {count}")
