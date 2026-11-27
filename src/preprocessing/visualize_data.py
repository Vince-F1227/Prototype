
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# LOAD DATASET
dataset_path = "dataset/raw/Crop_Dataset.csv"
df = pd.read_csv(dataset_path)

features = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]

# CREATE BOXPLOTS
for column in features:

    plt.figure(figsize=(14, 6))

    sns.boxplot(
        data=df,
        x="label",
        y=column
    )

    plt.title(f"{column} Distribution Across Crops")
    plt.xlabel("Crop")
    plt.ylabel(column)

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()
