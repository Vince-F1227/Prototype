
import pandas as pd
from sklearn.model_selection import train_test_split

# LOAD PREPARED DATASET
dataset_path = "dataset/processed/Crop_Dataset_Prepared.csv"
df = pd.read_csv(dataset_path)

print("\nTRAINING AND TESTING SPLIT")

# SEPARATE FEATURES AND TARGET
X = df.drop("label", axis=1)
y = df["label"]

# SPLIT DATASET (80% TRAINING, 20% TESTING)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# DISPLAY DATASET SIZES
print("\nDATASET SPLIT COMPLETED")

print("Original dataset:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTRAINING CLASS DISTRIBUTION")
print(y_train.value_counts().sort_index())

print("\nTESTING CLASS DISTRIBUTION")
print(y_test.value_counts().sort_index())

# SAVE SPLIT DATA
X_train.to_csv(
    "dataset/processed/X_train.csv",
    index=False
)

X_test.to_csv(
    "dataset/processed/X_test.csv",
    index=False
)

y_train.to_csv(
    "dataset/processed/y_train.csv",
    index=False
)

y_test.to_csv(
    "dataset/processed/y_test.csv",
    index=False
)

print("\nTRAINING AND TESTING DATA SAVED SUCCESSFULLY")
