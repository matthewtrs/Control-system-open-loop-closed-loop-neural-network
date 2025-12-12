import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys

# =================================================================
# 1. KONFIGURASI (DENGAN MOMENTUM)
# =================================================================
ARCHITECTURE = [3, 20, 10, 1]  # Sedikit diperbesar hidden layernya
LEARNING_RATE = 0.02           # Dinaikkan dikit
MOMENTUM = 0.9                 # Fitur Baru: Agar tidak macet
EPOCHS_FASE1 = 2000 
EPOCHS_FASE2 = 1000            # Diperlama biar sempat turun

print(f"Sistem: Hybrid + Momentum Optimization")
print(f"Arsitektur: {ARCHITECTURE}")

def act_tanh(x): return np.tanh(x)
def deriv_tanh(x): return 1 - x**2

def initialize_nguyen_widrow(arch):
    weights = []
    biases = []
    
    # Variabel untuk Momentum (Velocity)
    v_weights = []
    v_biases = []
    
    np.random.seed(42)
    for i in range(len(arch)-1):
        n_in = arch[i]
        n_out = arch[i+1]
        
        # Nguyen-Widrow
        beta = 0.7 * (n_out ** (1.0 / n_in))
        W = np.random.rand(n_in, n_out) - 0.5
        norm = np.linalg.norm(W, axis=0)
        W = (beta * W) / norm
        b = np.random.uniform(-beta, beta, (1, n_out))
        
        weights.append(W)
        biases.append(b)
        
        # Inisialisasi Velocity dengan 0
        v_weights.append(np.zeros_like(W))
        v_biases.append(np.zeros_like(b))
        
    return weights, biases, v_weights, v_biases

# =================================================================
# 2. CORE FUNCTIONS
# =================================================================
def forward_pass(X, weights, biases):
    activations = [X]
    curr_A = X
    for i in range(len(weights) - 1):
        Z = np.dot(curr_A, weights[i]) + biases[i]
        curr_A = act_tanh(Z)
        activations.append(curr_A)
    Z_last = np.dot(curr_A, weights[-1]) + biases[-1]
    curr_A = Z_last
    activations.append(curr_A)
    return curr_A, activations

def backprop_batch(X, Y, weights, biases, activations):
    N = X.shape[0]
    grad_W = [np.zeros_like(w) for w in weights]
    grad_b = [np.zeros_like(b) for b in biases]
    
    dZ = Y - activations[-1] # Error
    
    grad_W[-1] = np.dot(activations[-2].T, dZ) / N
    grad_b[-1] = np.sum(dZ, axis=0, keepdims=True) / N
    
    for i in range(len(weights) - 2, -1, -1):
        dZ_next = dZ
        W_next = weights[i+1]
        delta = np.dot(dZ_next, W_next.T)
        dZ = delta * deriv_tanh(activations[i+1])
        grad_W[i] = np.dot(activations[i].T, dZ) / N
        grad_b[i] = np.sum(dZ, axis=0, keepdims=True) / N
    return grad_W, grad_b

def backprop_single(y_true, y_pred, activations, weights, biases):
    grad_W = [np.zeros_like(w) for w in weights]
    grad_b = [np.zeros_like(b) for b in biases]
    
    delta = np.array([y_true - y_pred]).reshape(1, -1)
    
    grad_W[-1] = np.dot(activations[-2].T, delta)
    grad_b[-1] = delta
    
    for i in range(len(weights) - 2, -1, -1):
        delta = np.dot(delta, weights[i+1].T) * deriv_tanh(activations[i+1])
        grad_W[i] = np.dot(activations[i].T, delta)
        grad_b[i] = delta
    return grad_W, grad_b

# =================================================================
# 3. READ DATA & PREP
# =================================================================
try:
    file_path = r"C:\Altair\Code\Pemod\cessna_pitch_altitude.csv"
    df = pd.read_csv(file_path)
    total_data = len(df)
    print(f"\n[INFO] Data Terbaca: {total_data} baris.")
    raw_pitch = df.iloc[:, 0].values.reshape(-1, 1)
    raw_alt = df.iloc[:, 1].values.reshape(-1, 1)
except:
    print("[WARN] Dummy Data Mode")
    t = np.linspace(0, 20, 500)
    raw_pitch = np.sin(t).reshape(-1, 1) * 10
    raw_alt = (np.cos(t) * 100 + 1000).reshape(-1, 1)

min_p, max_p = np.min(raw_pitch), np.max(raw_pitch)
min_a, max_a = np.min(raw_alt), np.max(raw_alt)

def scaler(v, min_v, max_v): return (v - min_v)/(max_v - min_v + 1e-6) * 2 - 1
def descaler(v, min_v, max_v): return (v + 1)/2 * (max_v - min_v) + min_v

p_norm = scaler(raw_pitch, min_p, max_p)
a_norm = scaler(raw_alt, min_a, max_a)

X_data, Y_data = [], []
for k in range(1, len(p_norm)):
    X_data.append([p_norm[k,0], p_norm[k-1,0], a_norm[k-1,0]])
    Y_data.append([a_norm[k,0]])

X, Y = np.array(X_data), np.array(Y_data)
split = int(0.8 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_test, Y_test = X[split:], Y[split:]

weights, biases, v_weights, v_biases = initialize_nguyen_widrow(ARCHITECTURE)

# =================================================================
# 4. FASE 1: OPEN LOOP (BATCH + MOMENTUM)
# =================================================================
print("\n--- Fase 1: Open Loop (Batch) ---")
loss_history = []

for i in range(EPOCHS_FASE1):
    Y_pred, activations = forward_pass(X_train, weights, biases)
    mse = np.mean((Y_train - Y_pred)**2)
    loss_history.append(mse)
    
    gW, gb = backprop_batch(X_train, Y_train, weights, biases, activations)
    
    # Update dengan Momentum
    for j in range(len(weights)):
        v_weights[j] = MOMENTUM * v_weights[j] + LEARNING_RATE * gW[j]
        v_biases[j]  = MOMENTUM * v_biases[j]  + LEARNING_RATE * gb[j]
        
        weights[j] += v_weights[j]
        biases[j]  += v_biases[j]
        
    if i % 500 == 0:
        print(f"Epoch {i} | MSE: {mse:.6f}")

print(f"Akhir Fase 1 | MSE: {mse:.6f}")

# =================================================================
# 5. FASE 2: CLOSED LOOP (SEQUENTIAL + MOMENTUM)
# =================================================================
print("\n--- Fase 2: Closed Loop (Sequential) ---")
print("Reset Momentum agar tidak overshoot...")

# Reset Velocity untuk Fase 2 (Penting!)
for j in range(len(weights)):
    v_weights[j] = np.zeros_like(v_weights[j])
    v_biases[j] = np.zeros_like(v_biases[j])

loss_f2 = []
# Learning rate jangan terlalu kecil, momentum akan menjaganya stabil
lr_f2 = LEARNING_RATE * 0.5 

for i in range(EPOCHS_FASE2):
    sqerr = []
    prev_pred = X_train[0, 2] # Alt Awal
    
    for k in range(len(X_train)):
        # Input: [Pitch_k, Pitch_k-1, Alt_PRED_k-1]
        x_in = np.array([[ X_train[k,0], X_train[k,1], prev_pred ]])
        y_target = Y_train[k, 0]
        
        y_out, acts = forward_pass(x_in, weights, biases)
        pred_val = y_out[0,0]
        
        sqerr.append((y_target - pred_val)**2)
        
        # Backprop
        gW, gb = backprop_single(y_target, pred_val, acts, weights, biases)
        
        # Update Momentum Sequential
        for j in range(len(weights)):
            v_weights[j] = MOMENTUM * v_weights[j] + lr_f2 * gW[j]
            v_biases[j]  = MOMENTUM * v_biases[j]  + lr_f2 * gb[j]
            
            weights[j] += v_weights[j]
            biases[j]  += v_biases[j]
            
        prev_pred = pred_val # Feedback Loop
    
    mse = np.mean(sqerr)
    loss_f2.append(mse)
    
    if i % 100 == 0:
        print(f"Epoch {i} | MSE: {mse:.6f}")

# =================================================================
# 6. TESTING
# =================================================================
print("\n--- Testing Result ---")
preds = []
curr = X_test[0, 2]

for k in range(len(X_test)):
    x_in = np.array([[ X_test[k,0], X_test[k,1], curr ]])
    out, _ = forward_pass(x_in, weights, biases)
    val = out[0,0]
    preds.append(val)
    curr = val

preds = np.array(preds).reshape(-1,1)
real_ft = descaler(Y_test, min_a, max_a)
pred_ft = descaler(preds, min_a, max_a)
rmse = np.sqrt(np.mean((real_ft - pred_ft)**2))

plt.figure(figsize=(10,5))
plt.plot(real_ft, label='Asli (Sensor)', linewidth=2)
plt.plot(pred_ft, '--', label=f'Prediksi Closed Loop (RMSE: {rmse:.2f})', linewidth=2)
plt.title(f"Hybrid Training dengan Momentum | RMSE: {rmse:.2f} ft")
plt.legend(); plt.grid(True)
plt.show()