import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
import joblib

# Setup folder biar nggak error kalau belum ada
os.makedirs('model', exist_ok=True)
os.makedirs('static', exist_ok=True)

print("[INFO] Membaca Dataset Asuransi Lokal...")
# Baca dataset lokal lu
df = pd.read_csv('insurance.csv')

# Preprocessing: Ubah teks jadi angka biner
df['sex'] = df['sex'].map({'male': 1, 'female': 0})
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})
# Drop kolom region biar form web nggak terlalu panjang
df = df.drop('region', axis=1)

# Pisahkan fitur (X) dan target (y)
X = df.drop('charges', axis=1)
y = df['charges']

# Split data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalisasi Fitur (X) dan Target (y) pakai StandardScaler
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

print("[INFO] Membangun Arsitektur Backpropagation...")
model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(8, activation='relu'),
    Dense(1, activation='linear') # Output linear untuk prediksi regresi (angka/harga)
])

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Early stopping (berhenti kalau validasi loss naik/stuck selama 15 epoch)
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

print("[INFO] Memulai Proses Training (Epochs)...")
history = model.fit(X_train_scaled, y_train_scaled, epochs=150, batch_size=16, 
                    validation_data=(X_test_scaled, y_test_scaled), callbacks=[early_stopping])

# Simpan Model dan Scaler
model.save('model/bp_model.keras')
joblib.dump(scaler_X, 'model/scaler_X.pkl')
joblib.dump(scaler_y, 'model/scaler_y.pkl')
print("[INFO] Model & Scaler berhasil disimpan ke folder 'model'!")

# Plot Hasil Evaluasi
plt.style.use('ggplot')

# Grafik Loss (MSE)
plt.figure()
plt.plot(history.history['loss'], label='Loss Training (MSE)')
plt.plot(history.history['val_loss'], label='Loss Validasi (MSE)')
plt.title('Grafik Evaluasi Loss Model')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('static/loss_plot.png')

# Grafik MAE
plt.figure()
plt.plot(history.history['mae'], label='MAE Training')
plt.plot(history.history['val_mae'], label='MAE Validasi')
plt.title('Grafik Mean Absolute Error')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.savefig('static/mae_plot.png')
print("[INFO] Grafik berhasil di-generate di folder 'static'!")