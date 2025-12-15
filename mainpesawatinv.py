import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 0. CONFIGURATION & GENERATE DUMMY DATASET
# ==========================================
FILE_PATH = "C:\Altair\Code\Pemod\cessna_pitch_altitude.csv"

def generate_dummy_data():
    """Generate dummy dataset if file doesn't exist"""
    if not os.path.exists(FILE_PATH):
        print("File not found. Creating dummy dataset...")
        t = np.linspace(0, 100, 1000)
        
        # Pitch signal (Input) 
        pitch = 5 * np.sin(0.1 * t) + 2 * np.sin(0.5 * t) + np.random.normal(0, 0.2, 1000)
        
        # Altitude signal (Output) 
        altitude = np.zeros_like(pitch)
        current_altitude = 1000 
        
        for i in range(1, len(t)):
            input_effect = pitch[i-1] if i > 1 else 0
            delta_h = input_effect * 2.5 + np.random.normal(0, 0.1) 
            current_altitude += delta_h
            altitude[i] = current_altitude
            
        df = pd.DataFrame({'Pitch': pitch, 'Altitude': altitude})
        df.to_csv(FILE_PATH, index=False)
        print(f"Dataset created successfully: {FILE_PATH}")
    else:
        print(f"Dataset found: {FILE_PATH}")

generate_dummy_data()

# ==========================================
# 1. NEURAL NETWORK CLASS (SGD / VECTORIZED)
# ==========================================
class BPNN_Manual:
    def __init__(self, input_size, hidden_size, output_size):
        np.random.seed(42)
        
        # Xavier Initialization
        limit = np.sqrt(6 / (input_size + hidden_size))
        self.w1 = np.random.uniform(-limit, limit, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        
        limit_out = np.sqrt(6 / (hidden_size + output_size))
        self.w2 = np.random.uniform(-limit_out, limit_out, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    def activation_tanh(self, x):
        return np.tanh(x)

    def derivative_tanh(self, x):
        return 1.0 - np.tanh(x)**2

    def forward(self, X):
        """Forward pass - handles single or multiple data points"""
        self.input_layer = X
        self.hidden_input = np.dot(X, self.w1) + self.b1
        self.hidden_output = self.activation_tanh(self.hidden_input)
        self.final_output = np.dot(self.hidden_output, self.w2) + self.b2
        return self.final_output

    def train_sgd(self, X_train, y_train, X_val=None, y_val=None, epochs=1000, learning_rate=0.001):
        """
        Stochastic Gradient Descent Training
        Updates weights for each individual sample
        """
        train_loss_history = []
        val_loss_history = []
        n_samples = X_train.shape[0]

        for epoch in range(epochs):
            total_error = 0
            
            # Shuffle data (important for SGD convergence)
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            # Loop through each data point
            for i in range(n_samples):
                # 1. Get single sample (keep 2D shape: [1, features])
                x_single = X_shuffled[i:i+1]
                y_target = y_shuffled[i:i+1]
                
                # 2. Forward Pass
                h_in = np.dot(x_single, self.w1) + self.b1
                h_out = self.activation_tanh(h_in)
                out = np.dot(h_out, self.w2) + self.b2
                
                # 3. Calculate Error
                error = y_target - out
                total_error += error[0][0]**2
                
                # 4. Backward Pass
                # Fixed: Use positive gradient for gradient descent
                delta_output = 2 * error  # gradient of MSE
                
                # Hidden layer gradient
                d_tanh = 1.0 - h_out**2
                delta_hidden = np.dot(delta_output, self.w2.T) * d_tanh
                
                # 5. Update Weights (gradient descent: w = w - lr * gradient)
                self.w2 += learning_rate * np.dot(h_out.T, delta_output)
                self.b2 += learning_rate * delta_output
                
                self.w1 += learning_rate * np.dot(x_single.T, delta_hidden)
                self.b1 += learning_rate * delta_hidden
            
            # Calculate average MSE for this epoch
            avg_train_mse = total_error / n_samples
            train_loss_history.append(avg_train_mse)
            
            # Validation loss
            if X_val is not None and y_val is not None:
                val_pred = self.forward(X_val)
                val_mse = np.mean((y_val - val_pred)**2)
                val_loss_history.append(val_mse)
            
            if epoch % 100 == 0:
                if X_val is not None:
                    print(f"Epoch {epoch}, Train MSE: {avg_train_mse:.6f}, Val MSE: {val_mse:.6f}")
                else:
                    print(f"Epoch {epoch}, Train MSE: {avg_train_mse:.6f}")
                
        return train_loss_history, val_loss_history

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
class MinMaxNormalizer:
    def __init__(self, min_val=-1, max_val=1):
        self.min_val = min_val
        self.max_val = max_val
        self.data_min = None
        self.data_max = None

    def fit_transform(self, data):
        self.data_min = np.min(data)
        self.data_max = np.max(data)
        if self.data_max == self.data_min:
            return np.zeros_like(data)
        scaled = (data - self.data_min) / (self.data_max - self.data_min)
        return scaled * (self.max_val - self.min_val) + self.min_val

    def inverse_transform(self, data):
        if self.data_max == self.data_min:
            return np.full_like(data, self.data_min)
        scaled = (data - self.min_val) / (self.max_val - self.min_val)
        return scaled * (self.data_max - self.data_min) + self.data_min

# Load Data
print("\n--- Loading and Preprocessing Data ---")
df = pd.read_csv(FILE_PATH)
raw_pitch = df.iloc[:, 0].values
raw_altitude = df.iloc[:, 1].values

# Calculate Delta Altitude
delta_altitude = np.diff(raw_altitude, prepend=raw_altitude[0])
pitch_input = raw_pitch

# Normalization
scaler_u = MinMaxNormalizer()
scaler_dy = MinMaxNormalizer()
u_norm = scaler_u.fit_transform(pitch_input)
dy_norm = scaler_dy.fit_transform(delta_altitude)

# Create Windowed Dataset
def create_dataset(u, dy):
    X_plant, Y_plant = [], []
    X_inv, Y_inv = [], []
    for k in range(3, len(u)):
        # Plant Model: predicts dy[k] from u[k], u[k-1], u[k-2], dy[k-1], dy[k-2], dy[k-3]
        features_plant = [u[k], u[k-1], u[k-2], dy[k-1], dy[k-2], dy[k-3]]
        X_plant.append(features_plant)
        Y_plant.append([dy[k]])
        
        # Inverse Model: predicts u[k] from dy[k], dy[k-1], dy[k-2], dy[k-3], u[k-1], u[k-2]
        features_inv = [dy[k], dy[k-1], dy[k-2], dy[k-3], u[k-1], u[k-2]]
        X_inv.append(features_inv)
        Y_inv.append([u[k]])
    return np.array(X_plant), np.array(Y_plant), np.array(X_inv), np.array(Y_inv)

X_plant, Y_plant, X_inv, Y_inv = create_dataset(u_norm, dy_norm)

# Train/Validation Split
split_idx = int(0.8 * len(X_plant))
X_plant_train = X_plant[:split_idx]
X_plant_val = X_plant[split_idx:]
Y_plant_train = Y_plant[:split_idx]
Y_plant_val = Y_plant[split_idx:]

X_inv_train = X_inv[:split_idx]
Y_inv_train = Y_inv[:split_idx]

print(f"Training samples: {len(X_plant_train)}")
print(f"Validation samples: {len(X_plant_val)}")

# ==========================================
# 3. TRAINING PROCESS
# ==========================================
print("\n--- Training Plant Identification Model ---")
nn_plant = BPNN_Manual(input_size=6, hidden_size=12, output_size=1)
loss_plant_train, loss_plant_val = nn_plant.train_sgd(
    X_plant_train, Y_plant_train,
    X_plant_val, Y_plant_val,
    epochs=800,
    learning_rate=0.001
)

# Validate Plant Model
pred_plant = nn_plant.forward(X_plant_val)
plant_rmse = np.sqrt(np.mean((Y_plant_val - pred_plant)**2))
print(f"\nPlant Model Validation RMSE: {plant_rmse:.6f}")

# Plot Plant Training Results
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(loss_plant_train, 'b-', label='Train Loss', alpha=0.7)
axes[0].plot(loss_plant_val, 'r-', label='Val Loss', alpha=0.7)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE')
axes[0].set_title('Plant Model Training History')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(Y_plant_val[:200], 'r--', label='Actual', linewidth=2)
axes[1].plot(pred_plant[:200], 'b-', label='Predicted', alpha=0.7)
axes[1].set_xlabel('Sample')
axes[1].set_ylabel('Normalized Delta Altitude')
axes[1].set_title('Plant Model Predictions')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("\n--- Training Inverse Controller Model ---")
nn_inverse = BPNN_Manual(input_size=6, hidden_size=12, output_size=1)
loss_inverse_train, loss_inverse_val = nn_inverse.train_sgd(
    X_inv_train, Y_inv_train,
    epochs=1200,
    learning_rate=0.005
)

# Plot Inverse Training Results
plt.figure(figsize=(10, 4))
plt.plot(loss_inverse_train, 'b-', label='Train Loss', alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('Inverse Controller Training History')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# 4. CLOSED-LOOP SIMULATION
# ==========================================
print("\n--- Running Closed-Loop Simulation ---")

sim_steps = 200
time_sim = np.linspace(0, 20, sim_steps)

# Generate target trajectory
dt = time_sim[1] - time_sim[0]
target_position = 1.2 * np.sin(time_sim)
target_velocity = np.gradient(target_position, dt)

# Normalize target
target_norm = (target_velocity - scaler_dy.data_min) / (scaler_dy.data_max - scaler_dy.data_min)
target_norm = target_norm * 2 - 1

# Initialize memory buffers
u_history = [0.0, 0.0, 0.0]
dy_history = [0.0, 0.0, 0.0, 0.0]

actual_dy_output = []
control_signals = []
integral_error = 0.0
K_I = 0.3  # Integral gain

for k in range(sim_steps):
    reference_dy = target_norm[k]
    
    # Inverse Controller (Feedforward)
    inv_input = np.array([[ 
        reference_dy, dy_history[0], dy_history[1], dy_history[2], 
        u_history[0], u_history[1]
    ]])
    
    u_feedforward = nn_inverse.forward(inv_input)[0][0]
    
    # Integral Controller (Feedback)
    error = reference_dy - dy_history[0]
    integral_error += error * dt
    
    u_control = u_feedforward + K_I * integral_error
    
    # Saturation with smooth tanh
    u_control = np.tanh(u_control)
    
    # Low-pass filter for smoothing
    alpha = 0.8
    u_control = alpha * u_history[0] + (1 - alpha) * u_control
    
    control_signals.append(u_control)
    
    # Plant Model (System Response)
    plant_input = np.array([[ 
        u_control, u_history[0], u_history[1], 
        dy_history[0], dy_history[1], dy_history[2]
    ]])
    
    dy_actual = nn_plant.forward(plant_input)[0][0]
    actual_dy_output.append(dy_actual)
    
    # Update history buffers
    u_history = [u_control] + u_history[:-1]
    dy_history = [dy_actual] + dy_history[:-1]

# Denormalize results
target_real = scaler_dy.inverse_transform(target_norm)
output_real = scaler_dy.inverse_transform(np.array(actual_dy_output))
control_real = scaler_u.inverse_transform(np.array(control_signals))

# Calculate performance metrics
closed_loop_rmse = np.sqrt(np.mean((target_real - output_real)**2))
print(f"\nClosed-Loop RMSE: {closed_loop_rmse:.4f}")

# ==========================================
# 5. VISUALIZATION
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot 1: Tracking Performance
axes[0].plot(time_sim, target_real, 'r--', label='Target', linewidth=2)
axes[0].plot(time_sim, output_real, 'b-', label='Actual Output', alpha=0.8)
axes[0].set_ylabel('Delta Altitude')
axes[0].set_title(f'Closed-Loop Tracking Performance (RMSE: {closed_loop_rmse:.4f})')
axes[0].legend()
axes[0].grid(True)

# Plot 2: Tracking Error
tracking_error = target_real - output_real
axes[1].plot(time_sim, tracking_error, 'g-', alpha=0.7)
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1].set_ylabel('Tracking Error')
axes[1].set_title('Tracking Error Over Time')
axes[1].grid(True)

# Plot 3: Control Signal
axes[2].plot(time_sim, control_real, 'purple', linewidth=1.5)
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Control Signal (Pitch)')
axes[2].set_title('Control Signal')
axes[2].grid(True)

plt.tight_layout()
plt.show()

print("\n--- Simulation Complete ---")