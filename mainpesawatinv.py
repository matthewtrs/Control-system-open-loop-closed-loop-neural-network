import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys

# =================================================================
# 1. KONFIGURASI & PILIHAN AKTIVASI
# =================================================================
# GANTI BAGIAN INI UNTUK MENCOBA-COBA:
# Pilihan: "relu", "leaky_relu", "tanh", "sigmoid"
ACT_TYPE = "tanh"

ARCHITECTURE = [3, 10, 5, 1] 
LEARNING_RATE = 0.01 # Jika pakai Sigmoid/Tanh, boleh coba naikkan jadi 0.01
MOMENTUM = 0.9
EPOCHS = 5000 

print(f"=== INVERSE CONTROLLER TRAINING (Mode: {ACT_TYPE}) ===")

# --- KAMUS FUNGSI AKTIVASI ---
def relu(x): return np.maximum(0, x)
def d_relu(x): return (x > 0) * 1.0

def leaky_relu(x): return np.where(x > 0, x, x * 0.01)
def d_leaky_relu(x): return np.where(x > 0, 1, 0.01)

def tanh_act(x): return np.tanh(x)
def d_tanh(x): return 1 - x**2

def sigmoid(x): return 1 / (1 + np.exp(-x))
def d_sigmoid(x): 
    s = 1 / (1 + np.exp(-x))
    return s * (1 - s)

# Selector Logic
if ACT_TYPE == "relu":
    act_func, d_act_func = relu, d_relu
elif ACT_TYPE == "leaky_relu":
    act_func, d_act_func = leaky_relu, d_leaky_relu
elif ACT_TYPE == "tanh":
    act_func, d_act_func = tanh_act, d_tanh
elif ACT_TYPE == "sigmoid":
    act_func, d_act_func = sigmoid, d_sigmoid
else:
    sys.exit("Nama aktivasi salah! Pilih: relu, leaky_relu, tanh, sigmoid")

# --- INITIALIZATION (Otomatis sesuaikan dengan jenis aktivasi) ---
def initialize_network(arch):
    weights, biases, v_weights, v_biases = [], [], [], []
    np.random.seed(42)
    for i in range(len(arch)-1):
        n_in, n_out = arch[i], arch[i+1]
        
        # He Initialization (Bagus untuk ReLU/Leaky)
        if "relu" in ACT_TYPE:
            std = np.sqrt(2.0 / n_in)
            W = np.random.randn(n_in, n_out) * std
            b = np.zeros((1, n_out)) + 0.01
            
        # Xavier Initialization (Bagus untuk Tanh/Sigmoid)
        else:
            limit = np.sqrt(6 / (n_in + n_out))
            W = np.random.uniform(-limit, limit, (n_in, n_out))
            b = np.zeros((1, n_out))
            
        weights.append(W); biases.append(b)
        v_weights.append(np.zeros_like(W)); v_biases.append(np.zeros_like(b))
    return weights, biases, v_weights, v_biases

# =================================================================
# 2. CORE ENGINE
# =================================================================
def forward_pass(X, weights, biases):
    activations = [X]
    curr_A = X
    for i in range(len(weights) - 1):
        Z = np.dot(curr_A, weights[i]) + biases[i]
        curr_A = act_func(Z) # Panggil fungsi pilihan user
        activations.append(curr_A)
    
    # Layer output selalu Linear untuk Regresi
    Z_last = np.dot(curr_A, weights[-1]) + biases[-1]
    curr_A = Z_last 
    activations.append(curr_A)
    return curr_A, activations

def backprop_batch(X, Y, weights, biases, activations):
    N = X.shape[0]
    grad_W = [np.zeros_like(w) for w in weights]
    grad_b = [np.zeros_like(b) for b in biases]
    dZ = Y - activations[-1] # Error Term
    
    # Output Layer (Linear)
    grad_W[-1] = np.dot(activations[-2].T, dZ) / N
    grad_b[-1] = np.sum(dZ, axis=0, keepdims=True) / N
    
    # Hidden Layers (Sesuai Pilihan)
    for i in range(len(weights) - 2, -1, -1):
        delta = np.dot(dZ, weights[i+1].T)
        dZ = delta * d_act_func(activations[i+1]) # Turunan pilihan user
        grad_W[i] = np.dot(activations[i].T, dZ) / N
        grad_b[i] = np.sum(dZ, axis=0, keepdims=True) / N
    return grad_W, grad_b

# =================================================================
# 3. LOAD & PREPROCESS DATA (METODE DELTA/SPEED)
# =================================================================
file_source = "data_plant_cessna.txt"
try:
    df = pd.read_csv(file_source, comment='#')
    raw_pitch = df.iloc[:, 0].values.reshape(-1, 1)
    # Gunakan Alt Model (Kolom 2) karena lebih smooth untuk Inverse
    raw_alt = df.iloc[:, 2].values.reshape(-1, 1) 
except:
    sys.exit("[ERROR] File 'data_plant_cessna.txt' tidak ditemukan.")

# Hitung Delta (Kecepatan Naik/Turun)
diff_alt = np.diff(raw_alt, axis=0) 
diff_pitch = raw_pitch[1:] # Adjust length

# Normalisasi (Z-Score / Standardization) -> Paling aman untuk Neural Net
mean_d, std_d = np.mean(diff_alt), np.std(diff_alt)
diff_norm = (diff_alt - mean_d) / (std_d + 1e-8)

mean_p, std_p = np.mean(diff_pitch), np.std(diff_pitch)
pitch_norm = (diff_pitch - mean_p) / (std_p + 1e-8)

# Input Controller: [Target_Speed(k+1), Current_Speed(k), Prev_Speed(k-1)]
# Target Output: [Pitch(k)]
X_inv, Y_inv = [], []

for k in range(1, len(diff_norm) - 1):
    vec = [diff_norm[k+1, 0], diff_norm[k, 0], diff_norm[k-1, 0]]
    X_inv.append(vec)
    Y_inv.append([pitch_norm[k, 0]])

X, Y = np.array(X_inv), np.array(Y_inv)

# Split
split = int(0.8 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_test, Y_test = X[split:], Y[split:]

weights, biases, v_weights, v_biases = initialize_network(ARCHITECTURE)

# =================================================================
# 4. TRAINING LOOP
# =================================================================
loss_hist = []
print(f"Training started with {ACT_TYPE}...")

for i in range(EPOCHS):
    Y_pred, acts = forward_pass(X_train, weights, biases)
    mse = np.mean((Y_train - Y_pred)**2)
    loss_hist.append(mse)
    
    gW, gb = backprop_batch(X_train, Y_train, weights, biases, acts)
    
    # Update w/ Momentum
    for j in range(len(weights)):
        v_weights[j] = MOMENTUM * v_weights[j] + LEARNING_RATE * gW[j]
        v_biases[j]  = MOMENTUM * v_biases[j]  + LEARNING_RATE * gb[j]
        weights[j] += v_weights[j]
        biases[j]  += v_biases[j]

    if i % 1000 == 0:
        print(f"Epoch {i} | MSE: {mse:.6f}")

print(f"Final MSE: {mse:.6f}")

# =================================================================
# 5. VALIDASI & SIMPAN OUTPUT TXT
# =================================================================
# Prediksi Full Data
pred_pitch_norm, _ = forward_pass(X, weights, biases)

# Denormalisasi ke Derajat Asli
pred_pitch_deg = (pred_pitch_norm * std_p) + mean_p
real_pitch_deg = (Y * std_p) + mean_p

# Visualisasi
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.plot(loss_hist)
plt.title(f"Loss Curve ({ACT_TYPE})")

plt.subplot(2, 1, 2)
# Zoom 500 data pertama biar jelas
zoom = 500
plt.plot(real_pitch_deg[:zoom], 'b', alpha=0.6, label='Pilot (Real)')
plt.plot(pred_pitch_deg[:zoom], 'r--', linewidth=2, label=f'Controller ({ACT_TYPE})')
plt.title(f"Validasi Controller: {ACT_TYPE.upper()}")
plt.ylabel("Pitch (deg)"); plt.legend(); plt.grid(True)
plt.tight_layout()
plt.show()

# --- EXPORT KE TXT ---
filename_out = "control_signal_output.txt"
print(f"\n[INFO] Menyimpan hasil ke '{filename_out}'...")

# Kita ambil Altitude Referensi (Target) yang sesuai dengan data X
# Ingat X mulai dari index 1 karena proses diff, dan array alt mulai dari 0
# X[k] corresponds to diff_norm[k]. Target masa depan adalah diff_norm[k+1].
# Kita ambil raw_alt yang sesuai timingnya.
# Agar aman, kita ambil saja raw_alt_model yang dipotong sesuai panjang output prediksi

# raw_alt_model panjangnya N. diff panjangnya N-1. X panjangnya N-3.
# Kita sesuaikan potongannya:
len_out = len(pred_pitch_deg)
alt_ref_final = raw_alt[2 : 2+len_out] 

data_export = np.hstack((alt_ref_final, pred_pitch_deg))

header_txt = f"Config: {ACT_TYPE}, Arch: {ARCHITECTURE}\nTarget_Altitude_Ref,Controller_Pitch_Command"
np.savetxt(filename_out, data_export, fmt='%.6f', delimiter=',', header=header_txt)

print("[SUKSES] Data tersimpan.")
print("Format: Kolom 1 = Target Altitude, Kolom 2 = Pitch Output AI")