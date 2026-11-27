
import pandas as pd

# LOAD DATASET
dataset_path = "dataset/raw/Crop_Dataset.csv"

df = pd.read_csv(dataset_path)

print("\nDATASET INFORMATION")

# Dataset dimensions
print("\nDATASET SIZE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Data types
print("\nDATA TYPES")
print(df.dtypes)

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Unique values in each column
print("\nUNIQUE VALUES")
print(df.nunique())

# Crop distribution
print("\nCROP DISTRIBUTION")
print(df["label"].value_counts())
