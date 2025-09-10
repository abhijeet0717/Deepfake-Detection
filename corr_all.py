import os
import pandas as pd
import numpy as np

au_csv_folder = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real"
results = []

def process_au_file(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()  # Strip leading/trailing spaces from column names

    # Extract AU columns
    au_columns = [col for col in df.columns if col.startswith('AU')]
    if not au_columns:
        print(f" No AU columns found in {file_path}")
        return None, None

    df = df[au_columns].dropna(how='all')
    if df.empty:
        print(f" Skipping {file_path} (AU columns all NaN)")
        return None, None

    # Correlation and Covariance
    
    corr_matrix = df.corr()
    cov_matrix = df.cov()

    corr_vals = corr_matrix.values
    avg_corr = (np.sum(np.abs(corr_vals)) - np.trace(np.abs(corr_vals))) / (corr_vals.shape[0]**2 - corr_vals.shape[0])

    cov_vals = cov_matrix.values
    avg_cov = (np.sum(cov_vals) - np.trace(cov_vals)) / (cov_vals.shape[0]**2 - cov_vals.shape[0])

    return avg_corr, avg_cov

# Process all CSVs
for filename in os.listdir(au_csv_folder):
    if filename.endswith('.csv'):
        file_path = os.path.join(au_csv_folder, filename)
        print(f"\n Processing: {filename}")
        avg_corr, avg_cov = process_au_file(file_path)
        if avg_corr is not None:
            results.append({
                'Video': filename,
                'Avg_Correlation': avg_corr,
                'Avg_Covariance': avg_cov
            })

# Save summary
if results:
    summary_df = pd.DataFrame(results)
    summary_csv = os.path.join(au_csv_folder, "AU_summary_stats.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n Summary saved at: {summary_csv}")
else:
    print("\n No valid AU data processed.")
