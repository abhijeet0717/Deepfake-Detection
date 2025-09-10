import os
import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LayerNormalization, Dropout, MultiHeadAttention, Add, GlobalAveragePooling1D, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import tensorflow as tf

# --- Config ---
real_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real"
fake_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_synthesis"
window_size = 72
stride = 8

# --- Feature Extraction ---
def extract_corr_features(csv_path, label):
    try:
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
    except Exception as e:
        print(f"⚠️ Error processing {csv_path}: {e}")
        return []

# --- Process Data ---
all_data = []
for folder, label in [(real_dir, 0), (fake_dir, 1)]:
    for file in os.listdir(folder):
        if file.endswith(".csv"):
            path = os.path.join(folder, file)
            print("Processing:", path)
            features = extract_corr_features(path, label)
            all_data.extend(features)

# --- Dataset Setup ---
n_features = 136
columns = [f"AU_corr_{i}" for i in range(n_features)] + ["label"]
df_all = pd.DataFrame(all_data, columns=columns)

# Clean and preprocess
df_all = df_all.dropna(subset=["label"])
df_all = df_all[df_all["label"].isin([0, 1])]
df_all["label"] = df_all["label"].astype(int)

X = df_all.drop("label", axis=1).values
y = df_all["label"].values

# Feature normalization - critical for transformer performance
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

# Handle NaN values after correlation calculation
X_normalized = np.nan_to_num(X_normalized, nan=0.0)
 
# Reshape: (samples, time_steps, features_per_step) → (N, 17, 8)
X_reshaped = X_normalized.reshape(-1, 17, 8)
y_cat = to_categorical(y, num_classes=2)

X_train, X_test, y_train, y_test = train_test_split(X_reshaped, y_cat, test_size=0.2, stratify=y, random_state=42)

# Compute class weights for imbalanced data
class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"Class weights: {class_weight_dict}")

# --- Enhanced Transformer Encoder Block ---
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
    # Multi-head attention
    attention_output = MultiHeadAttention(
        key_dim=head_size, 
        num_heads=num_heads,
        dropout=dropout
    )(inputs, inputs)
    attention_output = Dropout(dropout)(attention_output)
    attention_output = Add()([attention_output, inputs])
    attention_output = LayerNormalization(epsilon=1e-6)(attention_output)

    # Feed-forward network with GELU activation
    ffn_output = Dense(ff_dim, activation="gelu", kernel_regularizer=l2(0.001))(attention_output)
    ffn_output = Dropout(dropout)(ffn_output)
    ffn_output = Dense(inputs.shape[-1], kernel_regularizer=l2(0.001))(ffn_output)
    ffn_output = Add()([ffn_output, attention_output])
    ffn_output = LayerNormalization(epsilon=1e-6)(ffn_output)
    
    return ffn_output

# --- Build Enhanced Transformer Model ---
input_layer = Input(shape=(17, 8))

# Add positional encoding-like embedding
x = Dense(64, activation="gelu")(input_layer)
x = BatchNormalization()(x)
x = Dropout(0.1)(x)

# Multiple transformer encoder layers
x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.15)
x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.15)
x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=64, dropout=0.2)

# Global pooling and classification head
x = GlobalAveragePooling1D()(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation="gelu", kernel_regularizer=l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.2)(x)
x = Dense(64, activation="gelu", kernel_regularizer=l2(0.001))(x)
x = Dropout(0.1)(x)
output_layer = Dense(2, activation="softmax")(x)

model = Model(inputs=input_layer, outputs=output_layer)

# Enhanced optimizer with custom learning rate
optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
model.compile(
    optimizer=optimizer, 
    loss="categorical_crossentropy", 
    metrics=["accuracy", "precision", "recall"]
)

# --- Enhanced Training with Callbacks ---
print("Training Enhanced Transformer model...")
print(f"Dataset shape: X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"Class distribution in training: {np.bincount(np.argmax(y_train, axis=1))}")

# Define callbacks for better training
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        'best_transformer_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train with enhanced parameters
history = model.fit(
    X_train, y_train,
    batch_size=16,  # Smaller batch size for better gradient updates
    epochs=100,     # More epochs with early stopping
    validation_data=(X_test, y_test),
    class_weight=class_weight_dict,  # Handle class imbalance
    callbacks=callbacks,
    verbose=1
)

# --- Enhanced Evaluation ---
print("\n" + "="*50)
print("ENHANCED TRANSFORMER MODEL EVALUATION")
print("="*50)

# Load best model if saved
try:
    model.load_weights('best_transformer_model.h5')
    print("✅ Loaded best model weights")
except:
    print("⚠️ Using final model weights")

# Predictions
y_pred_probs = model.predict(X_test, batch_size=16, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Detailed metrics
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print(f"\n📊 PERFORMANCE METRICS:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print(f"\n📈 CONFUSION MATRIX:")
cm = confusion_matrix(y_true, y_pred)
print(f"True Negative:  {cm[0,0]}")
print(f"False Positive: {cm[0,1]}")
print(f"False Negative: {cm[1,0]}")
print(f"True Positive:  {cm[1,1]}")

print("\n📋 DETAILED CLASSIFICATION REPORT:")
print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))

# Save results
results_text = f"""
ENHANCED TRANSFORMER MODEL RESULTS
==================================
Accuracy:  {accuracy:.4f}
Precision: {precision:.4f}
Recall:    {recall:.4f}
F1-Score:  {f1:.4f}

Confusion Matrix:
{cm}

Classification Report:
{classification_report(y_true, y_pred, target_names=['Real', 'Fake'])}
"""

with open("enhanced_transformer_results.txt", "w") as f:
    f.write(results_text)

print("\n✅ Results saved to 'enhanced_transformer_results.txt'")
print("✅ Best model saved as 'best_transformer_model.h5'")
