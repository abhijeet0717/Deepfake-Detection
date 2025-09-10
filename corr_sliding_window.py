import os
import pandas as pd
import numpy as np
from itertools import combinations

# --- CONFIGURATION ---
csv_file = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real\id0_0000.csv"  # Replace with your CSV
window_size = 72
stride = 8

# --- LOAD CSV ---
df = pd.read_csv(csv_file)
df.columns = df.columns.str.strip()  # Clean column names

# --- Extract AU intensity columns only (ending with '_r') ---
au_columns = [col for col in df.columns if col.startswith('AU') and col.endswith('_r')]
df_au = df[au_columns].dropna(how='all')

# --- Generate sliding windows and compute correlations ---
correlation_records = []
for start in range(0, len(df_au) - window_size + 1, stride):
    window = df_au.iloc[start:start + window_size]
    
    # Remove AUs with no variance
    window = window.loc[:, window.nunique() > 1]
    if window.shape[1] < 2:
        continue

    corr_matrix = window.corr()

    # Extract upper-triangular pairwise correlations (excluding diagonal)
    for au1, au2 in combinations(window.columns, 2):
        corr_val = corr_matrix.loc[au1, au2]
        correlation_records.append({
            'AU1': au1,
            'AU2': au2,
            'Correlation': corr_val,
            'WindowStartFrame': start
        })

# --- Convert to DataFrame ---
corr_df = pd.DataFrame(correlation_records)

# --- Optional: Save to CSV ---
corr_df.to_csv("au_pairwise_correlations.csv", index=False)

print("AU correlation extraction completed. Total records:", len(corr_df))
