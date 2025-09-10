import os
import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

real_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real"
fake_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_synthesis"

window_size = 72
stride = 8


def extract_corr_features(csv_path, label):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    au_cols = [c for c in df.columns if c.startswith("AU") and c.endswith("_r")]
    df = df[au_cols].dropna(how='all')

    data = []
    for start in range(0, len(df) - window_size + 1, stride):
        window = df.iloc[start:start + window_size]
        window = window.loc[:, window.nunique() > 1]
        if window.shape[1] < 2:
            continue
        corr = window.corr()
        features = []
        for au1, au2 in combinations(window.columns, 2):
            features.append(corr.loc[au1, au2])
        features.append(label)
        data.append(features)
    return data


# Process all videos
all_data = []
for folder, label in [(real_dir, 0), (fake_dir, 1)]:
    for file in os.listdir(folder):
        if file.endswith(".csv"):
            path = os.path.join(folder, file)
            print("Processing:", path)
            features = extract_corr_features(path, label)
            all_data.extend(features)

# Build dataset
n_features = 136  # For 17 AUs
columns = [f"AU_corr_{i}" for i in range(n_features)] + ["label"]
df_all = pd.DataFrame(all_data, columns=columns)

df_all.to_csv("correlation_features_dataset.csv", index=False)

# Drop rows with missing label
df_all = df_all.dropna(subset=["label"])

# Ensure label column is integer
df_all["label"] = df_all["label"].astype(int)

# Now split
X = df_all.drop("label", axis=1)
y = df_all["label"]

print("Real (label=0):", sum(df_all["label"] == 0))
print("Fake (label=1):", sum(df_all["label"] == 1))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

clf = LogisticRegression(max_iter=1000)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print(" Classification Report:")
print(classification_report(y_test, y_pred))