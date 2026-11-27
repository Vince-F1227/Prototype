
import pandas as pd

# LOAD ORIGINAL DATASET
dataset_path = "dataset/raw/Crop_Dataset.csv"
df = pd.read_csv(dataset_path)

features = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]

print("\nOUTLIER INSPECTION")

# Check potential outliers separately for each crop
# This avoids treating naturally different crop
# requirements as unusual compared with other crops.

outlier_counts = {}

for crop in df["label"].unique():

    crop_data = df[df["label"] == crop]

    for column in features:

        Q1 = crop_data[column].quantile(0.25)
        Q3 = crop_data[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = crop_data[
            (crop_data[column] < lower_bound) |
            (crop_data[column] > upper_bound)
        ]

        outlier_counts[(crop, column)] = len(outliers)

# Display total potential outliers per feature
print("\nTOTAL POTENTIAL OUTLIERS PER FEATURE")

for column in features:

    total = sum(
        count
        for (crop, feature), count in outlier_counts.items()
        if feature == column
    )

    print(f"{column}: {total}")

# Display potential outliers per crop
print("\nPOTENTIAL OUTLIERS PER CROP")

results = pd.DataFrame(
    outlier_counts,
    index=["Outlier Count"]
).T

results.index.names = ["Crop", "Feature"]

print(results.to_string())
