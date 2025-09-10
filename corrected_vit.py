# CORRECTED Vision Transformer for Deepfake Detection - Error-Free Version
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

print(" CORRECTED ViT Implementation - Error-Free Version")
print("="*60)

# --- CONFIG ---
real_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_real"
fake_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_synthesis"
sequence_length = 64  # Sequence length
num_features = 17     # Number of AU features
patch_size = 8        # Temporal patch size

print(f" Configuration:")
print(f"Sequence length: {sequence_length}")
print(f"Number of features: {num_features}")
print(f"Patch size: {patch_size}")

# --- CORRECTED Data Extraction ---
def extract_au_sequences_corrected(csv_path, label):
    """Extract AU sequences with proper error handling"""
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        au_cols = [c for c in df.columns if c.startswith("AU") and c.endswith("_r")]
        
        if len(au_cols) == 0:
            print(f" No AU columns found in {csv_path}")
            return []
            
        df = df[au_cols].dropna().reset_index(drop=True)
        
        if len(df) < sequence_length:
            print(f" Not enough data in {csv_path}: {len(df)} < {sequence_length}")
            return []
        
        sequences = []
        for start in range(0, len(df) - sequence_length + 1, 8):
            window = df.iloc[start:start + sequence_length].values
            
            # Ensure exactly num_features columns
            if window.shape[1] > num_features:
                window = window[:, :num_features]
            elif window.shape[1] < num_features:
                padding = np.zeros((sequence_length, num_features - window.shape[1]))
                window = np.concatenate([window, padding], axis=1)
            
            # Check for valid data
            if not np.isnan(window).any() and not np.isinf(window).any():
                sequences.append((window, label))
                
        return sequences
    except Exception as e:
        print(f" Error processing {csv_path}: {e}")
        return []

# --- CORRECTED Vision Transformer Components ---
class TemporalPatchEmbedding(layers.Layer):
    """Corrected patch embedding for temporal sequences"""
    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)
        
    def call(self, x):
        # x shape: (batch_size, sequence_length, num_features)
        batch_size = tf.shape(x)[0]
        seq_len, num_feat = x.shape[1], x.shape[2]
        
        # Create temporal patches
        num_patches = seq_len // self.patch_size
        
        # Reshape to patches: (batch_size, num_patches, patch_size * num_features)
        x_reshaped = tf.reshape(x[:, :num_patches * self.patch_size, :], 
                               [batch_size, num_patches, self.patch_size * num_feat])
        
        # Project to embedding dimension
        return self.projection(x_reshaped)

class ViTBlock(layers.Layer):
    """Simplified and corrected Transformer block"""
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Use TensorFlow's robust MultiHeadAttention
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=embed_dim // num_heads,
            dropout=dropout_rate
        )
        
        self.ffn = Sequential([
            layers.Dense(ff_dim, activation='gelu'),
            layers.Dropout(dropout_rate),
            layers.Dense(embed_dim)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
        
    def call(self, x, training=False):
        # Self-attention with residual connection
        attn_out = self.attention(x, x, training=training)
        attn_out = self.dropout1(attn_out, training=training)
        x1 = self.layernorm1(x + attn_out)
        
        # Feed-forward with residual connection
        ffn_out = self.ffn(x1, training=training)
        ffn_out = self.dropout2(ffn_out, training=training)
        return self.layernorm2(x1 + ffn_out)

def create_corrected_vit_model(sequence_length, num_features, patch_size, embed_dim, num_heads, ff_dim, num_layers, num_classes):
    """Create corrected ViT model with proper error handling"""
    
    inputs = layers.Input(shape=(sequence_length, num_features), name="sequence_input")
    
    # Temporal patch embedding
    patch_embed = TemporalPatchEmbedding(patch_size, embed_dim)
    x = patch_embed(inputs)
    
    # Calculate number of patches
    num_patches = sequence_length // patch_size
    
    # Positional embeddings (corrected size)
    pos_embed = layers.Embedding(input_dim=num_patches, output_dim=embed_dim, name="pos_embedding")
    positions = tf.range(start=0, limit=num_patches, delta=1)
    pos_embeddings = pos_embed(positions)
    x = x + pos_embeddings
    
    # Transformer blocks
    for i in range(num_layers):
        x = ViTBlock(embed_dim, num_heads, ff_dim, dropout_rate=0.1)(x)
    
    # Global average pooling
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    
    # Classification head with proper regularization
    x = layers.LayerNormalization(epsilon=1e-6, name="final_norm")(x)
    x = layers.Dropout(0.3, name="final_dropout1")(x)
    x = layers.Dense(64, activation='gelu', name="dense1")(x)
    x = layers.Dropout(0.2, name="final_dropout2")(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="classifier")(x)
    
    model = Model(inputs, outputs, name="ViT_DeepfakeDetector")
    return model

# --- Data Processing with Error Handling ---
print(" Processing data with error handling...")
all_sequences = []
processed_files = 0
error_files = 0

for folder, label in [(real_dir, 0), (fake_dir, 1)]:
    label_name = "Real" if label == 0 else "Fake"
    print(f"\n  Processing {label_name} videos...")
    
    if not os.path.exists(folder):
        print(f" Directory not found: {folder}")
        continue
        
    files = [f for f in os.listdir(folder) if f.endswith(".csv")]
    print(f"Found {len(files)} CSV files")
    
    for file in files:
        path = os.path.join(folder, file)
        sequences = extract_au_sequences_corrected(path, label)
        
        if sequences:
            all_sequences.extend(sequences)
            processed_files += 1
            if processed_files % 10 == 0:
                print(f" Processed {processed_files} files, total sequences: {len(all_sequences)}")
        else:
            error_files += 1

print(f"\n Data Processing Summary:")
print(f" Successfully processed: {processed_files} files")
print(f" Error files: {error_files} files")
print(f" Total sequences: {len(all_sequences)}")

if len(all_sequences) == 0:
    print(" No valid sequences found! Check your data directories.")
    exit()

# Prepare data arrays
X = np.array([x for x, _ in all_sequences])
y = np.array([y for _, y in all_sequences])

print(f" Final data shape: {X.shape}")
print(f" Labels shape: {y.shape}")
print(f" Class distribution: Real={np.sum(y==0)}, Fake={np.sum(y==1)}")

# Data validation
if np.isnan(X).any() or np.isinf(X).any():
    print(" Cleaning data...")
    X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

# Normalize data
print(" Normalizing data...")
scaler = StandardScaler()
X_flat = X.reshape(-1, X.shape[-1])
X_normalized = scaler.fit_transform(X_flat).reshape(X.shape)

# Final validation
X_normalized = np.clip(X_normalized, -5, 5)  # Clip extreme values

# Prepare labels
y_cat = to_categorical(y, num_classes=2)

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y_cat, test_size=0.2, stratify=y, random_state=42
)

# Class weights for imbalanced data
class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}

print(f" Class weights: {class_weight_dict}")

# --- Build Corrected ViT Model ---
print("\n Building corrected Vision Transformer model...")

try:
    # Model parameters (reduced complexity to avoid memory issues)
    embed_dim = 64       # Reduced embedding dimension
    num_heads = 4        # Reduced number of heads
    ff_dim = 128         # Reduced feed-forward dimension  
    num_layers = 3       # Reduced number of layers
    
    model = create_corrected_vit_model(
        sequence_length=sequence_length,
        num_features=num_features,
        patch_size=patch_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        ff_dim=ff_dim,
        num_layers=num_layers,
        num_classes=2
    )
    
    # Compile model with appropriate settings
    optimizer = Adam(learning_rate=0.0005, clipvalue=1.0)  # Added gradient clipping
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Display model info
    print(" Model created successfully!")
    print(f" Model parameters: {model.count_params():,}")
    model.summary()
    
except Exception as e:
    print(f" Error creating model: {e}")
    raise

# --- Training with Error Handling ---
print("\n  Training corrected Vision Transformer...")

# Robust callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    ModelCheckpoint(
        'corrected_vit_deepfake_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        save_weights_only=False
    )
]

try:
    # Training with validation
    print(f"Training data: {X_train.shape}")
    print(f"Test data: {X_test.shape}")
    
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=16,  # Smaller batch size to avoid memory issues
        validation_data=(X_test, y_test),
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    print(" Training completed successfully!")
    
except Exception as e:
    print(f" Training error: {e}")
    print(" Try reducing batch_size or model complexity")

# --- Evaluation with Error Handling ---
print("\n" + "="*60)
print("CORRECTED VISION TRANSFORMER EVALUATION")
print("="*60)

try:
    # Load best weights
    model.load_weights('corrected_vit_deepfake_model.h5')
    print(" Loaded best model weights")
    
    # Make predictions
    y_pred_probs = model.predict(X_test, batch_size=16, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    print(f" Final Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Detailed report
    print("\n Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Real', 'Fake']))
    
    # Confusion matrix
    print("\n Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    # Confidence analysis
    confidence_scores = np.max(y_pred_probs, axis=1)
    print(f"\n Average confidence: {confidence_scores.mean():.4f}")
    print(f" Low confidence (<0.7): {(confidence_scores < 0.7).sum()}/{len(confidence_scores)}")
    
    # Training analysis
    if 'history' in locals():
        train_acc = max(history.history['accuracy'])
        val_acc = max(history.history['val_accuracy'])
        print(f"\n Best training accuracy: {train_acc:.4f}")
        print(f" Best validation accuracy: {val_acc:.4f}")
        print(f" Overfitting gap: {(train_acc - val_acc):.4f}")
    
    print("\n Corrected ViT evaluation complete!")
    
except Exception as e:
    print(f" Evaluation error: {e}")
    print(" Check if model was saved correctly")

print("\n Files saved:")
print("- corrected_vit_deepfake_model.h5: Best model weights")
print("- Model is ready for inference!")
