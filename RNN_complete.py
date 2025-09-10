import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# --- CONFIG ---
real_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real"
fake_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_synthesis"
window_size = 72
stride = 8

# --- Raw AU Sequence Extraction ---
def extract_au_sequences(csv_path, label):
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        au_cols = [c for c in df.columns if c.startswith("AU") and c.endswith("_r")]
        df = df[au_cols].dropna().reset_index(drop=True)
        
        sequences = []
        for start in range(0, len(df) - window_size + 1, stride):
            window = df.iloc[start:start + window_size].values
            sequences.append((window, label))
        return sequences
    except Exception as e:
        print(f" Error processing {csv_path}: {e}")
        return []

# --- Collect Sequences ---
all_sequences = []
for folder, label in [(real_dir, 0), (fake_dir, 1)]:
    for file in os.listdir(folder):
        if file.endswith(".csv"):
            print("Processing:", file)
            path = os.path.join(folder, file)
            sequences = extract_au_sequences(path, label)
            all_sequences.extend(sequences)

# --- Split into X and y ---
X = np.array([x for x, _ in all_sequences])   # shape: (samples, 72, 17)
y = np.array([y for _, y in all_sequences])
y_cat = to_categorical(y, num_classes=2)

print(" Final data shape:", X.shape)

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, stratify=y, random_state=42)

# --- LSTM Model ---
model = Sequential([
    LSTM(64, return_sequences=False, input_shape=(window_size, X.shape[2])),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# --- Evaluate ---
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

print(" Classification Report (Raw AU + LSTM):")
print(classification_report(y_true, y_pred))
