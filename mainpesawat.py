import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================================================================
# 1. SETUP DATA
# =================================================================
FILE_PATH = r"cessna_pitch_altitude.csv"
df = pd.read_csv(FILE_PATH)

# Raw Data
raw_pitch = df.iloc[:, 0].values.reshape(-1, 1)
raw_alt = df.iloc[:, 1].values.reshape(-1, 1)

# Target: Delta Altitude (Naik/Turun berapa ft)
delta_alt = np.diff(raw_alt, axis=0)

# Input untuk Phase 1 (Teacher Forcing / Open Loop)
# Input: [Pitch(k), Pitch(k-1), Alt_Asli(k-1)]
X_p_k = raw_pitch[1:]       # Pitch Current
X_p_km1 = raw_pitch[:-1]    # Pitch Previous
X_a_km1 = raw_alt[:-1]      # Alt Previous (SENSOR)

# Gabung Data
X_OL = np.hstack((X_p_k, X_p_km1, X_a_km1))
Y_target = delta_alt

# Split Train/Test
split = int(0.8 * len(X_OL))

# Normalisasi (PENTING SEKALI UNTUK INPUT ALTITUDE)
class RobustScaler:
    def fit(self, data):
        self.mean = np.mean(data, axis=0)
        self.scale = np.std(data, axis=0) + 1e-6
    def transform(self, data):
        return (data - self.mean) / self.scale
    def inverse(self, data): # Khusus Output
        return (data * self.scale) + self.mean

# Scaler Input (3 kolom) dan Output (1 kolom)
sc_x = RobustScaler()
sc_y = RobustScaler()

sc_x.fit(X_OL)
sc_y.fit(Y_target)

X_train_OL = sc_x.transform(X_OL[:split])
Y_train = sc_y.transform(Y_target[:split])

X_test_raw = X_OL[split:] # Simpan raw untuk test nanti
Y_test_real_traj = raw_alt[split+1:] 

# =================================================================
# 2. CONFIG NEURAL NETWORK
# =================================================================
# Input: Pitch, Pitch_old, Alt_old
EPOCHS_1 = 3000
EPOCHS_2 = 1000

input_size = 3 
hidden_size = 15
output_size = 1

learning_rate_1 = 0.01 # LR Phase 1
learning_rate_2 = 0.001 # LR Phase 2 (Lebih kecil biar stabil)

np.random.seed(42)
W1 = np.random.randn(input_size, hidden_size) * 0.1
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.1
b2 = np.zeros((1, output_size))

# Fungsi Aktivasi
def tanh(x): return np.tanh(x)

def dtanh(x): return 1 - x**2

def forward(x, w1, b1, w2, b2):
    z1 = np.dot(x, w1) + b1
    a1 = tanh(z1)
    z2 = np.dot(a1, w2) + b2
    return z2, a1

# =================================================================
# 3. PHASE 1: OPEN LOOP TRAINING (TEACHER FORCING)
# =================================================================
print("--- PHASE 1: OPEN LOOP TRAINING (Teacher Forcing) ---")
print("Belajar fisika dasar: Hubungan Pitch dan Delta Alt")

loss_history = []

for i in range(EPOCHS_1):
    # Forward dengan Input Sensor Asli
    y_pred, a1 = forward(X_train_OL, W1, b1, W2, b2)
    
    # Error
    error = Y_train - y_pred
    mse = np.mean(error**2)
    loss_history.append(mse)
    
    # Backprop
    N = len(X_train_OL)
    d_out = error * (-2/N)
    
    dW2 = np.dot(a1.T, d_out)
    db2 = np.sum(d_out, axis=0, keepdims=True)
    d_hidden = np.dot(d_out, W2.T) * dtanh(a1)
    dW1 = np.dot(X_train_OL.T, d_hidden)
    db1 = np.sum(d_hidden, axis=0, keepdims=True)
    
    # Update
    W1 -= learning_rate_1 * dW1; b1 -= learning_rate_1 * db1
    W2 -= learning_rate_1 * dW2; b2 -= learning_rate_1 * db2
    
    if i % 500 == 0: print(f"Epoch {i} | MSE: {mse:.6f}")

print(f"Selesai Phase 1. MSE: {mse:.6f}")

# =================================================================
# 4. PHASE 2: CLOSED LOOP TRAINING (RECURRENT LEARNING)
# =================================================================
print("\n--- PHASE 2: CLOSED LOOP TRAINING (Trajectory Correction) ---")
print("Sekarang NN memakai output prediksinya sendiri sebagai input.")
print("Ini akan memperbaiki 'Drift' 115ft tadi.")


# Gunakan data training yang sama, tapi cara feeding-nya beda (Sequential)

# Kita perlu akses raw data Pitch untuk konstruksi input manual
pitch_train_curr = raw_pitch[1:split+1]
pitch_train_prev = raw_pitch[:split]
start_alt_train = raw_alt[0] # Initial Condition

for ep in range(EPOCHS_2):
    
    # --- SIMULASI FORWARD (Sequential) ---
    # Kita tidak bisa pakai matrix batch langsung karena Alt(k) bergantung Alt(k-1)
    # Tapi untuk training cepat, kita pakai pendekatan "Series-Parallel Hybrid"
    # atau kita update gradien setiap step (SGD) -> Paling akurat untuk RNN
    
    mse_total = 0
    curr_alt_sim = start_alt_train[0] # Reset posisi pesawat
    
    # Loop data poin per poin (memang lebih lambat, tapi ini Closed Loop sejati)
    for k in range(len(Y_train)):
        
        # 1. Construct Input: [Pitch(k), Pitch(k-1), PREV_MODEL_ALT]
        # Alt harus dinormalisasi dulu sebelum masuk NN
        prev_alt_norm = (curr_alt_sim - sc_x.mean[2]) / sc_x.scale[2]
        
        # Ambil Pitch dari data (sudah dinormalkan di X_train_OL)
        # Struktur X_train_OL: Col 0=Pitch, Col 1=Pitch_old, Col 2=Alt_old(Asli)
        # Kita ganti Col 2 dengan prev_alt_norm (Feedback Sendiri)
        
        input_vector = X_train_OL[k].reshape(1, -1).copy()
        input_vector[0, 2] = prev_alt_norm # GANTI DATA SENSOR DENGAN MODEL
        
        # 2. Forward
        z1 = np.dot(input_vector, W1) + b1
        a1 = tanh(z1)
        pred_delta_norm = np.dot(a1, W2) + b2
        
        # 3. Hitung Alt Baru (Integrasi)
        pred_delta_real = (pred_delta_norm * sc_y.scale) + sc_y.mean
        curr_alt_sim = curr_alt_sim + pred_delta_real[0, 0]
        
        # 4. Hitung Error (Target Delta Asli vs Prediksi)
        # Kita pakai error local delta agar gradien stabil
        target_val = Y_train[k]
        err = target_val - pred_delta_norm
        mse_total += err**2
        
        # 5. Backprop (SGD) - Update bobot langsung tiap langkah
        # Ini memaksa NN "on track"
        d_out = err * -1.0 # SGD gradient scale
        
        dW2 = np.dot(a1.T, d_out)
        db2 = d_out
        
        d_h = np.dot(d_out, W2.T) * dtanh(a1)
        dW1 = np.dot(input_vector.T, d_h)
        db1 = d_h
        
        # Update dengan LR kecil
        W1 -= learning_rate_2 * dW1; b1 -= learning_rate_2 * db1
        W2 -= learning_rate_2 * dW2; b2 -= learning_rate_2 * db2
    
    mean_mse = mse_total / len(Y_train)
    if ep % 200 == 0:
        print(f"Epoch {ep} | MSE Closed Loop: {mean_mse[0][0]:.6f}")

print("Selesai Phase 2.")

# =================================================================
# 5. FINAL TEST (PURE SIMULATION)
# =================================================================
print("\n--- FINAL TEST (FREE RUNNING) ---")
sim_alt_test = []
curr_alt = raw_alt[split][0] # Start posisi Test
sim_alt_test.append(curr_alt)

for k in range(len(X_test_raw)):
    # Construct Input: Pitch Real, Pitch Old Real, ALTITUDE MODEL (Feedback)
    p_k = X_test_raw[k, 0]
    p_km1 = X_test_raw[k, 1]
    
    # Alt feedback (Normalize)
    alt_fb_norm = (curr_alt - sc_x.mean[2]) / sc_x.scale[2]
    
    # Input Vector (Manual Normalized)
    # Pitch sudah normalized di array X_test_raw? Oh belum, X_test_raw itu X_OL[split:] yg blm transform
    # Kita ambil dari X_train_OL (eh salah, X_train_OL itu data latih).
    # Kita normalisasi manual input pitch-nya
    
    p_k_norm = (p_k - sc_x.mean[0]) / sc_x.scale[0]
    p_km1_norm = (p_km1 - sc_x.mean[1]) / sc_x.scale[1]
    
    x_in = np.array([[p_k_norm, p_km1_norm, alt_fb_norm]])
    
    # Predict
    pred_delta_n, _ = forward(x_in, W1, b1, W2, b2)
    
    # Denormalize Delta
    pred_delta = (pred_delta_n * sc_y.scale) + sc_y.mean
    
    # Integrate
    curr_alt = curr_alt + pred_delta[0, 0]
    sim_alt_test.append(curr_alt)

sim_alt_test = np.array(sim_alt_test[1:]).reshape(-1, 1)

# Hitung Error
rmse = np.sqrt(np.mean((Y_test_real_traj - sim_alt_test)**2))
print(f"Final RMSE (Closed Loop): {rmse:.4f} ft")

# Simpan Data (Pitch Input, Real Alt, Model Alt)
# Data Input Pitch (Unnormalized)
u_pitch_save = raw_pitch[split+1:]
# Samakan panjang
min_len = min(len(u_pitch_save), len(Y_test_real_traj), len(sim_alt_test))
data_export = np.hstack((u_pitch_save[:min_len], Y_test_real_traj[:min_len], sim_alt_test[:min_len]))

np.savetxt("data_plant_cessna.txt", data_export, fmt='%.6f', delimiter=',')
print("Data tersimpan di data_plant_cessna.txt")

# Plot
plt.figure(figsize=(10, 5))
plt.plot(Y_test_real_traj, label='Real Sensor')
plt.plot(sim_alt_test, '--', label=f'Model Closed Loop (RMSE: {rmse:.2f})')
plt.legend(); plt.grid(True); plt.show()