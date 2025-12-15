import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================================================================
# 1. SETUP DATA & KONFIGURASI DINAMIS
# =================================================================
FILE_PATH = r"cessna_pitch_altitude.csv"
# Dummy data generator jika file tidak ada (untuk testing)
# df = pd.DataFrame({'pitch': np.sin(np.linspace(0, 20, 500)), 'alt': np.linspace(0, 100, 500) + np.sin(np.linspace(0, 20, 500))*5})
# df.to_csv(FILE_PATH, index=False)

# --- USER CONFIGURATION (UBAH DISINI) ---
# Input Structure:
# NUM_LAG_X = 2  --> berarti pakai u(t), u(t-1)
# NUM_LAG_Y = 2  --> berarti pakai y(t-1), y(t-2) (Feedback)
NUM_LAG_X = 3  # Jumlah history input Pitch
NUM_LAG_Y = 3  # Jumlah history feedback Altitude

# Activation Function: "tanh", "relu", "leaky_relu", "sigmoid"
ACT_NAME = "tanh" 

# Neural Network Structure
# Layer pertama (Input) akan dihitung otomatis: NUM_LAG_X + NUM_LAG_Y
HIDDEN_LAYERS = [64,64,32] 

EPOCHS_1 = 3000
EPOCHS_2 = 1000
learning_rate_1 = 0.01
learning_rate_2 = 0.001
# ----------------------------------------

df = pd.read_csv(FILE_PATH)
raw_pitch = df.iloc[:, 0].values.reshape(-1, 1)
raw_alt = df.iloc[:, 1].values.reshape(-1, 1)

# Target kita adalah perubahan altitude (Delta Alt)
# y(t) di sini kita anggap state berikutnya, jadi input feedback adalah state sebelumnya
delta_alt = np.diff(raw_alt, axis=0)
raw_pitch = raw_pitch[:-1] # Samakan panjang dengan delta_alt
raw_alt_states = raw_alt[:-1] # Altitude absolut pada t (sebagai source feedback)

# --- FUNGSI PEMBUAT DATASET DINAMIS ---
def create_lagged_features(u_data, y_data, n_u, n_y):
    """
    Membuat matriks input X berdasarkan n_u (lag input) dan n_y (lag feedback).
    n_u = 2 -> [u(t), u(t-1)]
    n_y = 2 -> [y(t-1), y(t-2)] (Karena y(t) adalah target prediksi y(t+1) atau delta)
    """
    X_list = []
    start_idx = max(n_u, n_y)
    
    # Panjang data valid
    L = len(u_data)
    
    # 1. Buat Lag Input (u)
    # Kita butuh u(t), u(t-1)...
    # Jika n_u=1 -> u(t)
    for i in range(n_u):
        # geser data
        X_list.append(u_data[start_idx-i : L-i])
        
    # 2. Buat Lag Output/Feedback (y)
    # Kita butuh y(t-1), y(t-2)... (karena current y adalah target di masa depan)
    # Biasanya model NARX: y(t+1) = f(y(t), y(t-1), u(t)...)
    # Disini kita prediksi delta dari state sekarang.
    for i in range(n_y):
        # Lag 0 dari y_data adalah y(t-1) relatif terhadap target delta
        X_list.append(y_data[start_idx-i : L-i])
        
    X_arr = np.hstack(X_list)
    
    # Target harus dipotong agar sinkron
    # Target delta_alt corresponding ke index start_idx sampai akhir
    Y_target_arr = delta_alt[start_idx:]
    
    return X_arr, Y_target_arr, start_idx

X_OL, Y_target, start_idx_valid = create_lagged_features(raw_pitch, raw_alt_states, NUM_LAG_X, NUM_LAG_Y)

input_dim = X_OL.shape[1]
LAYER_SIZES = [input_dim] + HIDDEN_LAYERS + [1]

print(f"Struktur Input Dinamis:")
print(f"- Lag Pitch (u): {NUM_LAG_X}")
print(f"- Lag Alt (y):   {NUM_LAG_Y}")
print(f"- Total Input Features: {input_dim}")
print(f"- Layer Sizes: {LAYER_SIZES}")

# Split Data
split = int(0.8 * len(X_OL))

class RobustScaler:
    def fit(self, data):
        self.mean = np.mean(data, axis=0)
        self.scale = np.std(data, axis=0) + 1e-6
    def transform(self, data):
        return (data - self.mean) / self.scale
    def inverse(self, data):
        return (data * self.scale) + self.mean

sc_x = RobustScaler()
sc_y = RobustScaler()
sc_x.fit(X_OL)
sc_y.fit(Y_target)

X_train_OL = sc_x.transform(X_OL[:split])
Y_train = sc_y.transform(Y_target[:split])

# Data Test Raw (untuk simulasi) - Ambil dari data asli yang belum dipotong scaler
# Kita perlu "u" masa depan untuk simulasi
raw_pitch_test = raw_pitch[start_idx_valid + split:]
raw_alt_test_traj = raw_alt[start_idx_valid + split + 1:] # Ground truth trajectory

# =================================================================
# 2. FUNGSI AKTIVASI & MODEL (PERBAIKAN)
# =================================================================

def relu(x): return np.maximum(0, x)
def d_relu(x): return (x > 0).astype(float)

def leaky_relu(x, alpha=0.01): return np.where(x > 0, x, x * alpha)
def d_leaky_relu(x, alpha=0.01): return np.where(x > 0, 1, alpha)

def sigmoid(x): return 1 / (1 + np.exp(-x))
def d_sigmoid(x): 
    s = sigmoid(x)
    return s * (1 - s)

# PERBAIKAN UTAMA DI SINI:
def tanh_act(x): return np.tanh(x)
def d_tanh_act(x): 
    # Rumus turunan tanh terhadap Z adalah (1 - tanh(Z)^2)
    return 1 - np.tanh(x)**2 

# Selector Dictionary
ACTIVATIONS = {
    "tanh": (tanh_act, d_tanh_act),
    "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
    "sigmoid": (sigmoid, d_sigmoid)
}

act_func, d_act_func = ACTIVATIONS[ACT_NAME]
print(f"Fungsi Aktivasi Terpilih: {ACT_NAME.upper()}")

np.random.seed(42)

def initialize_parameters(layer_sizes):
    parameters = {}
    L = len(layer_sizes) 
    for l in range(1, L):
        # He initialization for ReLU/Leaky, Xavier for Tanh/Sigmoid
        if "relu" in ACT_NAME:
            scale = np.sqrt(2. / layer_sizes[l-1])
        else:
            scale = np.sqrt(1. / layer_sizes[l-1])
            
        parameters['W' + str(l)] = np.random.randn(layer_sizes[l-1], layer_sizes[l]) * scale
        parameters['b' + str(l)] = np.zeros((1, layer_sizes[l]))
    return parameters

params = initialize_parameters(LAYER_SIZES)

def forward_dynamic(X, parameters):
    caches = {}
    A = X
    L = len(parameters) // 2
    
    for l in range(1, L):
        W = parameters['W' + str(l)]
        b = parameters['b' + str(l)]
        Z = np.dot(A, W) + b
        A = act_func(Z) # Panggil fungsi aktivasi terpilih
        
        caches['A' + str(l-1)] = X if l==1 else caches['A' + str(l-1)]
        caches['Z' + str(l)] = Z
        caches['A' + str(l)] = A
        
    # Output Layer (Linear)
    W_last = parameters['W' + str(L)]
    b_last = parameters['b' + str(L)]
    Z_last = np.dot(A, W_last) + b_last
    
    caches['A' + str(L-1)] = A
    caches['Z' + str(L)] = Z_last
    
    return Z_last, caches

def backward_dynamic(d_out, caches, parameters):
    grads = {}
    L = len(parameters) // 2
    
    # Backprop Output Layer (Linear)
    A_prev = caches['A' + str(L-1)]
    grads['dW' + str(L)] = np.dot(A_prev.T, d_out)
    grads['db' + str(L)] = np.sum(d_out, axis=0, keepdims=True)
    
    # dZ untuk layer hidden terakhir
    dZ = np.dot(d_out, parameters['W' + str(L)].T) * d_act_func(caches['Z' + str(L-1)]) 
    # Note: d_act_func dipanggil pada Z hidden layer terakhir, bukan A

    # Backprop Hidden Layers
    for l in reversed(range(1, L)):
        A_prev = caches['A' + str(l-1)] if l > 1 else caches['Input']
        
        grads['dW' + str(l)] = np.dot(A_prev.T, dZ)
        grads['db' + str(l)] = np.sum(dZ, axis=0, keepdims=True)
        
        if l > 1:
            W = parameters['W' + str(l)]
            # Turunan activation function
            # Ambil Z dari layer sebelumnya untuk menghitung turunan
            Z_prev_layer = caches['Z' + str(l-1)]
            dZ = np.dot(dZ, W.T) * d_act_func(Z_prev_layer)
            
    return grads

def update_parameters(parameters, grads, lr):
    L = len(parameters) // 2
    for l in range(1, L + 1):
        parameters['W' + str(l)] -= lr * grads['dW' + str(l)]
        parameters['b' + str(l)] -= lr * grads['db' + str(l)]
    return parameters

# =================================================================
# 3. PHASE 1: OPEN LOOP TRAINING
# =================================================================
print(f"--- PHASE 1: OPEN LOOP TRAINING ---")
for i in range(EPOCHS_1):
    y_pred, caches = forward_dynamic(X_train_OL, params)
    caches['Input'] = X_train_OL
    
    error = Y_train - y_pred
    mse = np.mean(error**2)
    
    N = len(X_train_OL)
    d_out = error * (-2/N)
    
    grads = backward_dynamic(d_out, caches, params)
    params = update_parameters(params, grads, learning_rate_1)
    
    if i % 500 == 0: print(f"Epoch {i} | MSE: {mse:.6f}")

print(f"Selesai Phase 1. MSE: {mse:.6f}")

# =================================================================
# 4. PHASE 2: CLOSED LOOP TRAINING (DINAMIS DENGAN BUFFER)
# =================================================================
print("\n--- PHASE 2: CLOSED LOOP TRAINING (Trajectory Correction) ---")

# Siapkan data mentah untuk training loop
# Kita butuh akses ke 'u' asli dan 'y' start
# Karena X_OL sudah terbentuk, kita ekstrak u-part nya saja agak rumit.
# Lebih mudah kita reconstruct input vector per step.

train_u_full = raw_pitch[:split + start_idx_valid] # Data pitch full untuk training area
train_y_start = raw_alt_states[:start_idx_valid]   # Data y awal untuk inisialisasi buffer

for ep in range(EPOCHS_2):
    mse_total = 0
    
    # Buffer History untuk Y (Feedback)
    # Diinisialisasi dengan nilai asli sebelum loop dimulai
    y_buffer = list(train_y_start[-NUM_LAG_Y:].flatten()) 
    
    # State Altitude saat ini (untuk integrasi fisika)
    curr_alt_sim = train_y_start[-1, 0] 
    
    # Loop over training samples
    # Kita mulai loop dari index dimana X_train_OL dimulai
    start_loop = start_idx_valid 
    
    for k in range(len(Y_train)):
        real_idx = start_loop + k
        
        # 1. Bangun Input Vector Dinamis
        # Bagian U (Pitch): Ambil dari data asli (u(t), u(t-1)...)
        u_features = []
        for lag in range(NUM_LAG_X):
            u_val = train_u_full[real_idx - lag, 0]
            u_norm = (u_val - sc_x.mean[lag]) / sc_x.scale[lag]
            u_features.append(u_norm)
            
        # Bagian Y (Feedback): Ambil dari Buffer Simulasi
        y_features = []
        for lag in range(NUM_LAG_Y):
            # Buffer urutannya: [y(t-N)... y(t-2), y(t-1)]
            # Kita mau ambil dari yang paling baru (y(t-1)) mundur ke belakang
            y_val = y_buffer[-(lag+1)] 
            # Perhatikan index scaler untuk y. 
            # Kolom scaler untuk y ada di index [NUM_LAG_X + lag]
            idx_scale = NUM_LAG_X + lag
            y_norm = (y_val - sc_x.mean[idx_scale]) / sc_x.scale[idx_scale]
            y_features.append(y_norm)
            
        input_vector = np.array([u_features + y_features]).reshape(1, -1)
        
        # 2. Forward
        pred_delta_norm, caches = forward_dynamic(input_vector, params)
        caches['Input'] = input_vector
        
        # 3. Update Fisika & Buffer
        pred_delta_real = (pred_delta_norm * sc_y.scale) + sc_y.mean
        curr_alt_sim = curr_alt_sim + pred_delta_real[0, 0]
        
        # Update buffer: Masukkan nilai baru, buang yang lama
        y_buffer.append(curr_alt_sim)
        y_buffer.pop(0) 
        
        # 4. Error Calculation
        target_val = Y_train[k]
        err = target_val - pred_delta_norm
        mse_total += err**2
        
        # 5. Backprop
        d_out = err * -1.0 # SGD style simple gradient
        grads = backward_dynamic(d_out, caches, params)
        params = update_parameters(params, grads, learning_rate_2)
        
    mean_mse = mse_total / len(Y_train)
    if ep % 200 == 0:
        print(f"Epoch {ep} | MSE Closed Loop: {mean_mse[0][0]:.6f}")

print("Selesai Phase 2.")

# =================================================================
# 5. FINAL TEST (DINAMIS & FREE RUNNING)
# =================================================================
print("\n--- FINAL TEST (FREE RUNNING) ---")

sim_alt_test = []

# Setup Buffer Awal untuk Test
# Ambil akhir dari data training/validasi sebagai start condition
initial_y_condition = raw_alt[split+start_idx_valid-NUM_LAG_Y : split+start_idx_valid]
y_buffer_test = list(initial_y_condition.flatten())

curr_alt_test = y_buffer_test[-1]
sim_alt_test.append(curr_alt_test) # t=0 simulasi

# Loop Test
for k in range(len(raw_pitch_test) - 1): # -1 karena butuh history u
    # Logic index agar sinkron dengan raw_pitch_test
    # raw_pitch_test dimulai dari t_split.
    # kita butuh u(t), u(t-1)... dari raw_pitch_test
    
    # Jika k < NUM_LAG_X, kita mungkin butuh data dari training set (overlap).
    # Untuk simplifikasi, kita asumsikan raw_pitch_test cukup panjang atau handle edge case
    # Di sini kita ambil data u secara sliding window dari array raw_pitch_test
    # (Pastikan array pitch test cukup panjang mencakup lag)
    
    # Construct U Input
    u_features = []
    can_simulate = True
    for lag in range(NUM_LAG_X):
        idx = k - lag
        if idx < 0:
            # Fallback ambil dari ekor training data jika index test minus
            u_val = raw_pitch[split+start_idx_valid + idx, 0]
        else:
            u_val = raw_pitch_test[idx, 0]
            
        u_norm = (u_val - sc_x.mean[lag]) / sc_x.scale[lag]
        u_features.append(u_norm)

    # Construct Y Input (dari buffer simulasi)
    y_features = []
    for lag in range(NUM_LAG_Y):
        y_val = y_buffer_test[-(lag+1)]
        idx_scale = NUM_LAG_X + lag
        y_norm = (y_val - sc_x.mean[idx_scale]) / sc_x.scale[idx_scale]
        y_features.append(y_norm)
        
    x_in = np.array([u_features + y_features]).reshape(1, -1)
    
    # Predict
    pred_delta_n, _ = forward_dynamic(x_in, params)
    pred_delta = (pred_delta_n * sc_y.scale) + sc_y.mean
    
    # Update State
    curr_alt_test = curr_alt_test + pred_delta[0, 0]
    sim_alt_test.append(curr_alt_test)
    
    # Update Buffer
    y_buffer_test.append(curr_alt_test)
    y_buffer_test.pop(0)

# Potong data agar panjangnya sama untuk plotting
sim_alt_test = np.array(sim_alt_test).reshape(-1, 1)

# Potong Ground Truth agar sama panjang dengan hasil sim
min_len = min(len(raw_alt_test_traj), len(sim_alt_test))
Y_real_plot = raw_alt_test_traj[:min_len]
Y_sim_plot = sim_alt_test[:min_len]

rmse = np.sqrt(np.mean((Y_real_plot - Y_sim_plot)**2))
print(f"Final RMSE (Closed Loop): {rmse:.4f} ft")

plt.figure(figsize=(12, 6))
plt.title(f"Dynamic NARX Model (Lags: x={NUM_LAG_X}, y={NUM_LAG_Y}) | Act: {ACT_NAME}")
plt.plot(Y_real_plot, 'k-', label='Real Sensor', alpha=0.7)
plt.plot(Y_sim_plot, 'r--', label=f'Simulation (RMSE: {rmse:.2f})', linewidth=2)
plt.legend()
plt.grid(True)
plt.show()