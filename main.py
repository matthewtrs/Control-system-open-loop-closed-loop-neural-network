import numpy as np
import matplotlib.pyplot as plt
import sys # Digunakan untuk melacak loss minimum

# =====================================================================
# === 1. PENGATURAN AWAL & GENERASI DATA (Tidak Diubah) ================
# =====================================================================

# --- PENGATURAN OLEH PENGGUNA ---
inisialisasi_metode = 'nguyen-widrow'
epochs_fase1 = 50
epochs_fase2 = 50
patience = 5
# --------------------------------

# Generate Data
N = 30000
x = np.random.uniform(-1, 1, N)
y = np.zeros(N)
for k in range(1, N):
    y[k] = (1 / (1 + y[k-1])**2) + 0.25*x[k] - 0.3*x[k-1]
X = np.array([[x[k], x[k-1], y[k-1]] for k in range(1, N)])
Y = y[1:]

# =====================================================================
# === NORMALISASI DI AWAL (PREPROCESSING) - CARA YANG BENAR ===========
# =====================================================================
print("Melakukan Normalisasi Min-Max pada data di awal (Preprocessing)...")
X_min, X_max = X.min(axis=0), X.max(axis=0)
Y_min, Y_max = Y.min(), Y.max()
X_norm = (X - X_min) / (X_max - X_min)
Y_norm = (Y - Y_min) / (Y_max - Y_min)

# Split Dataset
X_train, Y_train = X_norm[:15000], Y_norm[:15000]
X_val, Y_val = X_norm[10000:15000], Y_norm[10000:15000]
X_test, Y_test = X_norm[20000:], Y_norm[20000:]

# =====================================================================
# === 2. FUNGSI & INISIALISASI MODEL (Tidak Diubah) ===================
# =====================================================================

def sigmoid(z): return 1 / (1 + np.exp(-z))
def sigmoid_deriv(z): s = sigmoid(z); return s * (1 - s)
def tanh(z): return np.tanh(z)
def tanh_deriv(z): return 1 - np.tanh(z)**2
def relu(z): return np.maximum(0, z)
def relu_deriv(z): return (z > 0).astype(float)
activation = sigmoid
activation_deriv = sigmoid_deriv
n_input = 3
n_hidden = 2
n_output = 1
alpha = 0.01
rng = np.random.default_rng(42)

def inisialisasi_nguyen_widrow(n_input, n_hidden):
    beta = 0.7 * (n_hidden ** (1 / n_input))
    W1_rand = rng.uniform(-0.5, 0.5, (n_input, n_hidden))
    norm_W1 = np.sqrt(np.sum(W1_rand**2, axis=0))
    W1_nw = (beta * W1_rand) / norm_W1
    b1_nw = rng.uniform(-beta, beta, n_hidden)
    return W1_nw, b1_nw

if inisialisasi_metode == 'nguyen-widrow':
    print("Menggunakan inisialisasi bobot Nguyen-Widrow.")
    W1, b1 = inisialisasi_nguyen_widrow(n_input, n_hidden)
    W2 = rng.normal(0, 0.1, (n_hidden, n_output))
    b2 = np.zeros(n_output)
else:
    print("Menggunakan inisialisasi bobot Normal Random.")
    W1 = rng.normal(0, 0.1, (n_input, n_hidden))
    b1 = np.zeros(n_hidden)
    W2 = rng.normal(0, 0.1, (n_hidden, n_output))
    b2 = np.zeros(n_output)

# =====================================================================
# === 3. FASE 1: TRAINING (Open-Loop) dengan Early Stopping (Tidak Diubah)
# =====================================================================
print("\n--- MEMULAI FASE 1: TRAINING OPEN-LOOP ---")
train_loss, val_loss = [], []
min_val_loss = sys.float_info.max
epochs_no_improve = 0
best_W1, best_b1, best_W2, best_b2 = None, None, None, None

for epoch in range(epochs_fase1):
    sqerr = []
    for i in range(len(X_train)):
        x_i, y_true = X_train[i], Y_train[i]
        z1 = x_i @ W1 + b1; a1 = activation(z1); z2 = a1 @ W2 + b2; y_pred = z2[0]
        error = y_true - y_pred; sqerr.append(error**2)
        dW2 = np.outer(a1, error); db2 = error
        dz1 = (W2.flatten() * error) * activation_deriv(z1)
        dW1 = np.outer(x_i, dz1); db1 = dz1
        W2 += alpha * dW2.reshape(-1, 1); b2 += alpha * db2; W1 += alpha * dW1; b1 += alpha * db1
    mse_train = np.mean(sqerr); train_loss.append(mse_train)
    val_preds = []
    for j in range(len(X_val)):
        z1 = X_val[j] @ W1 + b1; a1 = activation(z1); z2 = a1 @ W2 + b2
        val_preds.append(z2[0])
    mse_val = np.mean((Y_val - np.array(val_preds))**2); val_loss.append(mse_val)
    print(f"Fase 1 - Epoch {epoch+1}/{epochs_fase1} - Train MSE: {mse_train:.5f} - Val MSE: {mse_val:.5f}")
    if mse_val < min_val_loss:
        best_W1, best_b1, best_W2, best_b2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()
        min_val_loss = mse_val
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= patience:
        print(f"Early stopping dipicu pada epoch {epoch+1}!")
        break

W1, b1, W2, b2 = best_W1, best_b1, best_W2, best_b2
fase1_epochs_ran = len(val_loss) # Simpan jumlah epoch fase 1 berjalan
print("Bobot terbaik dari Fase 1 telah dimuat.")

# =====================================================================
# === 4. FASE 2: TRAINING (Closed-Loop) dengan Early Stopping (Tidak Diubah)
# =====================================================================
print("\n--- MEMULAI FASE 2: TRAINING CLOSED-LOOP ---")
min_val_loss = sys.float_info.max
epochs_no_improve = 0
for epoch in range(epochs_fase2):
    sqerr = []
    y_pred_sebelumnya = Y_train[0]
    for i in range(len(X_train)):
        y_true = Y_train[i]
        x_i = np.array([X_train[i][0], X_train[i][1], y_pred_sebelumnya])
        z1 = x_i @ W1 + b1; a1 = activation(z1); z2 = a1 @ W2 + b2; y_pred = z2[0]
        error = y_true - y_pred; sqerr.append(error**2)
        dW2 = np.outer(a1, error); db2 = error
        dz1 = (W2.flatten() * error) * activation_deriv(z1)
        dW1 = np.outer(x_i, dz1); db1 = dz1
        W2 += alpha * dW2.reshape(-1, 1); b2 += alpha * db2; W1 += alpha * dW1; b1 += alpha * db1
        y_pred_sebelumnya = y_pred
    mse_train = np.mean(sqerr); train_loss.append(mse_train)
    val_preds = []
    for j in range(len(X_val)):
        z1 = X_val[j] @ W1 + b1; a1 = activation(z1); z2 = a1 @ W2 + b2
        val_preds.append(z2[0])
    mse_val = np.mean((Y_val - np.array(val_preds))**2); val_loss.append(mse_val)
    print(f"Fase 2 - Epoch {epoch+1}/{epochs_fase2} - Train MSE: {mse_train:.5f} - Val MSE: {mse_val:.5f}")
    if mse_val < min_val_loss:
        best_W1, best_b1, best_W2, best_b2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()
        min_val_loss = mse_val
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= patience:
        print(f"Early stopping dipicu pada epoch {epoch+1}!")
        break

W1, b1, W2, b2 = best_W1, best_b1, best_W2, best_b2
print("Bobot terbaik dari Fase 2 telah dimuat untuk testing akhir.")

# =====================================================================
# === 5. TESTING & ANALISIS (Penambahan Kembali Kode Plotting) ========
# =====================================================================
print("\n--- MEMULAI TESTING AKHIR ---")
test_preds = []
for j in range(len(X_test)):
    z1 = X_test[j] @ W1 + b1; a1 = activation(z1); z2 = a1 @ W2 + b2
    test_preds.append(z2[0])
mse_test = np.mean((Y_test - np.array(test_preds))**2)
test_preds_norm = np.array(test_preds)
Y_test_real = (Y_test * (Y_max - Y_min)) + Y_min
test_preds_real = (test_preds_norm * (Y_max - Y_min)) + Y_min
rmse = np.sqrt(np.mean((Y_test_real - test_preds_real)**2))
mae = np.mean(np.abs(Y_test_real - test_preds_real))
ss_res = np.sum((Y_test_real - test_preds_real)**2)
ss_tot = np.sum((Y_test_real - np.mean(Y_test_real))**2)
r2 = 1 - (ss_res / ss_tot)
print("="*30); print("METRIK PERFORMA PADA DATA TEST"); print("="*30)
print(f"Final Test MSE (Normalized) : {mse_test:.5f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE)   : {mae:.4f}")
print(f"R-squared (R²)              : {r2:.4f}\n")

# --- KODE PLOTTING DITAMBAHKAN KEMBALI DI SINI ---

# 1. Grafik Loss Training vs. Validasi
print("="*30); print("ANALISIS VISUAL"); print("="*30)
plt.figure(figsize=(12, 6))
plt.plot(train_loss, label="Train Loss")
plt.plot(val_loss, label="Val Loss")
# Tambahkan garis vertikal untuk menandai akhir Fase 1
plt.axvline(x=fase1_epochs_ran - 1, color='r', linestyle='--', linewidth=2, label="Akhir Fase 1")
plt.title("Kurva Loss Selama Training", fontsize=16)
plt.xlabel("Total Epoch Berjalan", fontsize=12)
plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
plt.legend()
plt.grid(True)
plt.show()

# 2. Grafik Prediksi vs. Aktual
plt.figure(figsize=(8, 8))
plt.scatter(Y_test_real, test_preds_real, alpha=0.3, label="Data Points")
plt.plot([Y_test_real.min(), Y_test_real.max()], [Y_test_real.min(), Y_test_real.max()], '--r', linewidth=2, label="Prediksi Sempurna (y=x)")
plt.title("Prediksi Model vs. Nilai Asli", fontsize=16)
plt.xlabel("Nilai Asli (Y_test_real)", fontsize=12)
plt.ylabel("Nilai Prediksi (test_preds_real)", fontsize=12)
plt.legend()
plt.grid(True)
plt.show()

# 3. Grafik Plot Time-Series
plt.figure(figsize=(15, 6))
# Plot 200 data pertama saja agar grafik tidak terlalu padat
plt.plot(Y_test_real[:200], label="Nilai Asli", color='blue', linewidth=2)
plt.plot(test_preds_real[:200], label="Nilai Prediksi", color='orange', linestyle='--')
plt.title("Perbandingan Sinyal Asli dan Prediksi (200 Data Pertama)", fontsize=16)
plt.xlabel("Time Step", fontsize=12)
plt.ylabel("Nilai", fontsize=12)
plt.legend()
plt.grid(True)
plt.show()

# 4. Grafik Distribusi Error (Residual Plot)
errors = Y_test_real - test_preds_real
plt.figure(figsize=(10, 5))
plt.hist(errors, bins=50, edgecolor='k', alpha=0.7)
plt.axvline(x=0, color='r', linestyle='--', linewidth=2, label="Error = 0")
plt.title("Distribusi Kesalahan Prediksi (Residuals)", fontsize=16)
plt.xlabel("Error (Nilai Asli - Nilai Prediksi)", fontsize=12)
plt.ylabel("Frekuensi", fontsize=12)
plt.legend()
plt.grid(True)
plt.show()