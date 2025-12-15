import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# FUNGSI AKTIVASI (EKSPERIMEN PROF BEN)
# ==========================================
class Activation:
    @staticmethod
    def tanh(x): return np.tanh(x)
    @staticmethod
    def d_tanh(x): return 1 - np.tanh(x)**2

    @staticmethod
    def sigmoid(x): return 1 / (1 + np.exp(-x))
    @staticmethod
    def d_sigmoid(x): 
        s = 1 / (1 + np.exp(-x))
        return s * (1 - s)

    @staticmethod
    def relu(x): return np.maximum(0, x)
    @staticmethod
    def d_relu(x): return np.where(x > 0, 1.0, 0.0)

# ==========================================
# KELAS NN MODIFIKASI (VECTORAL / SGD)
# ==========================================
class SGD_NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, act_func='tanh'):
        np.random.seed(42)
        self.w1 = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))
        
        # Pilih Fungsi Aktivasi
        if act_func == 'tanh':
            self.act = Activation.tanh
            self.d_act = Activation.d_tanh
        elif act_func == 'sigmoid':
            self.act = Activation.sigmoid
            self.d_act = Activation.d_sigmoid
        elif act_func == 'relu':
            self.act = Activation.relu
            self.d_act = Activation.d_relu

    def forward(self, X):
        # Forward pass (bisa vector atau matrix, fleksibel)
        self.input_layer = X
        self.hidden_input = np.dot(X, self.w1) + self.b1
        self.hidden_output = self.act(self.hidden_input)
        self.final_output = np.dot(self.hidden_output, self.w2) + self.b2
        return self.final_output

    def train_stochastic(self, X, y, epochs, learning_rate):
        """
        UPDATE VECTORAL: Bobot diupdate SETIAP 1 DATA POINT
        """
        loss_history = []
        n_samples = X.shape[0]

        for epoch in range(epochs):
            total_error = 0
            
            # Loop per SATU data point (Vectoral Processing)
            for i in range(n_samples):
                # Ambil 1 sampel saja, reshape agar tetap 2D (1, features)
                x_single = X[i:i+1] 
                y_target = y[i:i+1]
                
                # 1. Forward Single Point
                output = self.forward(x_single)
                
                # 2. Hitung Error
                error = y_target - output
                total_error += np.mean(error**2)
                
                # 3. Backward Pass (Single Point)
                # Gradient Output
                delta_output = -2 * error # Tidak dibagi n_samples karena cuma 1
                
                # Gradient Hidden
                delta_hidden = np.dot(delta_output, self.w2.T) * self.d_act(self.hidden_input)
                
                # 4. Update Bobot (LANGSUNG UPDATE)
                self.w2 -= learning_rate * np.dot(self.hidden_output.T, delta_output)
                self.b2 -= learning_rate * delta_output
                self.w1 -= learning_rate * np.dot(self.input_layer.T, delta_hidden)
                self.b1 -= learning_rate * delta_hidden
            
            avg_loss = total_error / n_samples
            loss_history.append(avg_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Avg Loss: {avg_loss:.6f}")
                
        return loss_history

# ==========================================
# DATA GENERATION (30.000 DATA)
# ==========================================
print("Generating 30,000 Synthetic Data...")
# Fungsi non-linear sederhana: y = sin(x) + 0.5*cos(2x)
N_TOTAL = 30000
x_data = np.linspace(-10, 10, N_TOTAL).reshape(-1, 1)
y_data = np.sin(x_data) + 0.5 * np.cos(2 * x_data) + np.random.normal(0, 0.05, (N_TOTAL, 1))

# Normalisasi MinMax (-1 to 1) agar Tanh bekerja optimal
x_norm = (x_data - x_data.min()) / (x_data.max() - x_data.min()) * 2 - 1
y_norm = (y_data - y_data.min()) / (y_data.max() - y_data.min()) * 2 - 1

# Splitting Data
# 15.000 Training
X_train = x_norm[:15000]
y_train = y_norm[:15000]

# 5.000 Validasi (Prof minta: 5000 + 5000 trakhir? Kita ambil slice yg jelas dulu)
# Kita ambil index 15000 sampai 20000
X_val = x_norm[15000:20000]
y_val = y_norm[15000:20000]

# 10.000 Testing
X_test = x_norm[20000:]
y_test = y_norm[20000:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ==========================================
# EKSPERIMEN 1: SGD dengan TANH
# ==========================================
print("\n--- Training SGD (Vectoral Update) with Tanh ---")
nn_sgd = SGD_NeuralNetwork(input_size=1, hidden_size=10, output_size=1, act_func='tanh')
# Epoch tidak perlu banyak karena SGD update ribuan kali per epoch
history_tanh = nn_sgd.train_stochastic(X_train, y_train, epochs=50, learning_rate=0.01)

# Validasi
pred_val = nn_sgd.forward(X_val)
val_loss = np.mean((y_val - pred_val)**2)
print(f"Validation MSE (Tanh): {val_loss:.6f}")

# ==========================================
# EKSPERIMEN 2: SGD dengan SIGMOID (Perbandingan)
# ==========================================
print("\n--- Training SGD (Vectoral Update) with Sigmoid ---")
nn_sig = SGD_NeuralNetwork(input_size=1, hidden_size=10, output_size=1, act_func='sigmoid')
history_sig = nn_sig.train_stochastic(X_train, y_train, epochs=50, learning_rate=0.01)

# Plot Perbandingan
plt.plot(history_tanh, label='Tanh Loss')
plt.plot(history_sig, label='Sigmoid Loss')
plt.title('Comparison of Activation Functions (SGD)')
plt.legend()
plt.show()