import pandas as pd
import matplotlib.pyplot as plt

# Load your CSV file
file_path = r"D:/research/OpenFaceOutput/id0_0000.csv"
df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Filter columns that represent AU intensities (ending with '_c')
au_columns = [col for col in df.columns if col.startswith("AU") and col.endswith("_c")]

# Calculate variance for each AU to find the one with max fluctuation
au_variances = df[au_columns].var()
most_variable_au = au_variances.idxmax()

# Plot the most fluctuating AU
plt.figure(figsize=(10, 5))
plt.plot(df['timestamp'], df[most_variable_au], label=most_variable_au, color='blue')
plt.title(f"{most_variable_au} Intensity Over Time")
plt.xlabel("Time (s) or Frame")
plt.ylabel("Intensity")
plt.ylim(0, 2)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
