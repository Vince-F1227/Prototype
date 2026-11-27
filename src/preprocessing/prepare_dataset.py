
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# LOAD ORIGINAL DATASET
dataset_path = "dataset/raw/Crop_Dataset.csv"
df = pd.read_csv(dataset_path)

print("\nDATASET PREPARATION")

# SEPARATE FEATURES AND TARGET
X = df.drop("label", axis=1)
y = df["label"]

print("\nFEATURES")
print(X.head())

print("\nTARGET")
print(y.head())

# ENCODE CROP LABELS
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# CREATE PREPARED DATASET
prepared_df = X.copy()
prepared_df["label"] = y_encoded

# DISPLAY ENCODING
print("\nCROP LABEL ENCODING")

for crop, number in zip(
    encoder.classes_,
    encoder.transform(encoder.classes_)
):
    print(f"{crop} = {number}")

# SAVE ENCODER
joblib.dump(
    encoder,
    "dataset/processed/label_encoder.pkl"
)

# SAVE PREPARED DATASET
prepared_df.to_csv(
    "dataset/processed/Crop_Dataset_Prepared.csv",
    index=False
)

print("\nPREPARATION COMPLETED")
print("Prepared dataset size:", prepared_df.shape)
print("Encoded crop classes:", len(encoder.classes_))
