import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from model_arch import create_model
import pickle
import os

DATA_FILE = '../data/keypoints.csv'
MODEL_PATH = 'isl_model.h5'
LABEL_PATH = 'label_encoder.pkl'

if not os.path.exists(DATA_FILE):
    print("Error: keypoints.csv not found. Run prepare_data.py first.")
    exit()

# 1. Load Data
df = pd.read_csv(DATA_FILE)

# 2. Separate Inputs (Features) and Output (Label)
X = df.iloc[:, :-1].values # All columns except the last one
y = df.iloc[:, -1].values  # The last column (Label)

# CRITICAL: Do NOT reshape. Keep it as (Samples, 84)
print(f"Input Shape: {X.shape}") 

# 3. Encode Labels (A -> 0, B -> 1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
with open(LABEL_PATH, 'wb') as f:
    pickle.dump(le, f)

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# 5. Create Model
# Input shape is (84,) because we have 42 coords per hand * 2 hands
model = create_model((84,), len(np.unique(y_encoded)))

callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy')
]

print("Starting Training...")
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100, batch_size=32, callbacks=callbacks)
print("Model Saved.")