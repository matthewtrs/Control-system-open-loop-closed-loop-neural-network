import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 0. CONFIGURATION
# ==========================================
FILE_PATH = "cessna_pitch_altitude.csv"

def generate_dummy_data():
    """Generate dummy dataset if file doesn't exist (for testing only)"""
    if not os.path.exists(FILE_PATH):
        print("File not found. Creating dummy dataset...")
        n_samples = 32000
        t = np.linspace(0, 320, n_samples)
        
        # Realistic pitch range: 0-2 degrees
        pitch = 1.2 + 0.3 * np.sin(0.05 * t) + 0.1 * np.sin(0.2 * t) + np.random.normal(0, 0.05, n_samples)
        pitch = np.clip(pitch, 0.5, 2.0)
        
        # Realistic altitude range: 40-45 ft with small variations
        altitude = np.zeros(n_samples)
        altitude[0] = 40.5
        
        for i in range(1, n_samples):
            # Small incremental changes based on pitch
            delta = (pitch[i] - 1.2) * 0.01 + np.random.normal(0, 0.001)
            altitude[i] = altitude[i-1] + delta
            altitude[i] = np.clip(altitude[i], 39.5, 41.5)
            
        df = pd.DataFrame({'pitch_deg': pitch, 'altitude_ft': altitude})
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

    def train_sgd(self, X_train, y_train, X_val=None, y_val=None, epochs=1000, learning_rate=0.001, print_every=100):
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
                delta_output = 2 * error  # gradient of MSE
                
                # Hidden layer gradient
                d_tanh = 1.0 - h_out**2
                delta_hidden = np.dot(delta_output, self.w2.T) * d_tanh
                
                # 5. Update Weights (gradient descent)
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
            
            if epoch % print_every == 0:
                if X_val is not None:
                    print(f"Epoch {epoch}/{epochs}, Train MSE: {avg_train_mse:.6f}, Val MSE: {val_mse:.6f}")
                else:
                    print(f"Epoch {epoch}/{epochs}, Train MSE: {avg_train_mse:.6f}")
                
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
        if abs(self.data_max - self.data_min) < 1e-10:
            print(f"Warning: Data has no variance (min={self.data_min}, max={self.data_max})")
            return np.zeros_like(data)
        scaled = (data - self.data_min) / (self.data_max - self.data_min)
        return scaled * (self.max_val - self.min_val) + self.min_val

    def inverse_transform(self, data):
        if abs(self.data_max - self.data_min) < 1e-10:
            return np.full_like(data, self.data_min)
        scaled = (data - self.min_val) / (self.max_val - self.min_val)
        return scaled * (self.data_max - self.data_min) + self.data_min

# ==========================================
# 3. LOAD AND PREPROCESS REAL DATA
# ==========================================
print("\n--- Loading and Preprocessing Data ---")

# Load data with proper header handling
df = pd.read_csv(FILE_PATH)
print(f"Loaded {len(df)} samples")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())

# Extract data from correct columns
raw_pitch = df['pitch_deg'].values
raw_altitude = df['altitude_ft'].values

print(f"\nData ranges:")
print(f"  Pitch: [{raw_pitch.min():.4f}, {raw_pitch.max():.4f}] degrees")
print(f"  Altitude: [{raw_altitude.min():.4f}, {raw_altitude.max():.4f}] feet")

# Calculate Delta Altitude (rate of change)
delta_altitude = np.diff(raw_altitude, prepend=raw_altitude[0])
print(f"  Delta Altitude: [{delta_altitude.min():.6f}, {delta_altitude.max():.6f}] feet/sample")

# Use pitch directly as input
pitch_input = raw_pitch

# Normalization to [-1, 1] range
scaler_u = MinMaxNormalizer()
scaler_dy = MinMaxNormalizer()
u_norm = scaler_u.fit_transform(pitch_input)
dy_norm = scaler_dy.fit_transform(delta_altitude)

print(f"\nNormalized ranges:")
print(f"  Pitch (u): [{u_norm.min():.4f}, {u_norm.max():.4f}]")
print(f"  Delta Altitude (dy): [{dy_norm.min():.4f}, {dy_norm.max():.4f}]")

# ==========================================
# 4. CREATE WINDOWED DATASET
# ==========================================
def create_dataset(u, dy, window_size=3):
    """
    Create time-series windowed dataset
    
    Plant Model: dy[k] = f(u[k], u[k-1], u[k-2], dy[k-1], dy[k-2], dy[k-3])
    Inverse Model: u[k] = f_inv(dy[k], dy[k-1], dy[k-2], dy[k-3], u[k-1], u[k-2])
    """
    X_plant, Y_plant = [], []
    X_inv, Y_inv = [], []
    
    for k in range(window_size, len(u)):
        # Plant Model features
        features_plant = [u[k], u[k-1], u[k-2], dy[k-1], dy[k-2], dy[k-3]]
        X_plant.append(features_plant)
        Y_plant.append([dy[k]])
        
        # Inverse Model features
        features_inv = [dy[k], dy[k-1], dy[k-2], dy[k-3], u[k-1], u[k-2]]
        X_inv.append(features_inv)
        Y_inv.append([u[k]])
        
    return np.array(X_plant), np.array(Y_plant), np.array(X_inv), np.array(Y_inv)

X_plant, Y_plant, X_inv, Y_inv = create_dataset(u_norm, dy_norm)

print(f"\nWindowed dataset created:")
print(f"  Plant samples: {len(X_plant)}")
print(f"  Inverse samples: {len(X_inv)}")

# Train/Validation Split (80/20)
split_idx = int(0.8 * len(X_plant))
X_plant_train = X_plant[:split_idx]
X_plant_val = X_plant[split_idx:]
Y_plant_train = Y_plant[:split_idx]
Y_plant_val = Y_plant[split_idx:]

X_inv_train = X_inv[:split_idx]
Y_inv_train = Y_inv[:split_idx]

print(f"\nTrain/Val split:")
print(f"  Training samples: {len(X_plant_train)}")
print(f"  Validation samples: {len(X_plant_val)}")

# ==========================================
# 5. TRAINING PLANT MODEL
# ==========================================
print("\n" + "="*60)
print("TRAINING PLANT IDENTIFICATION MODEL")
print("="*60)

nn_plant = BPNN_Manual(input_size=6, hidden_size=12, output_size=1)

# For 32k samples, reduce epochs but increase learning rate slightly
loss_plant_train, loss_plant_val = nn_plant.train_sgd(
    X_plant_train, Y_plant_train,
    X_plant_val, Y_plant_val,
    epochs=1000,  # Reduced for large dataset
    learning_rate=0.002,
    print_every=50
)

# Validate Plant Model
pred_plant = nn_plant.forward(X_plant_val)
plant_rmse = np.sqrt(np.mean((Y_plant_val - pred_plant)**2))
plant_rmse_real = np.sqrt(np.mean((scaler_dy.inverse_transform(Y_plant_val.flatten()) - 
                                   scaler_dy.inverse_transform(pred_plant.flatten()))**2))

print(f"\nPlant Model Performance:")
print(f"  Normalized RMSE: {plant_rmse:.6f}")
print(f"  Real-scale RMSE: {plant_rmse_real:.6f} feet/sample")

# Plot Plant Training Results
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(loss_plant_train, 'b-', label='Train Loss', alpha=0.7)
axes[0].plot(loss_plant_val, 'r-', label='Val Loss', alpha=0.7)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE')
axes[0].set_title('Plant Model Training History')
axes[0].legend()
axes[0].grid(True)
axes[0].set_yscale('log')

# Show predictions on real scale
plot_samples = min(500, len(Y_plant_val))
axes[1].plot(scaler_dy.inverse_transform(Y_plant_val[:plot_samples].flatten()), 
             'r--', label='Actual', linewidth=2, alpha=0.6)
axes[1].plot(scaler_dy.inverse_transform(pred_plant[:plot_samples].flatten()), 
             'b-', label='Predicted', alpha=0.7)
axes[1].set_xlabel('Sample')
axes[1].set_ylabel('Delta Altitude (ft/sample)')
axes[1].set_title(f'Plant Model Predictions (RMSE: {plant_rmse_real:.6f})')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ==========================================
# 6. TRAINING INVERSE CONTROLLER
# ==========================================
print("\n" + "="*60)
print("TRAINING INVERSE CONTROLLER MODEL")
print("="*60)

nn_inverse = BPNN_Manual(input_size=6, hidden_size=12, output_size=1)
loss_inverse_train, loss_inverse_val = nn_inverse.train_sgd(
    X_inv_train, Y_inv_train,
    epochs=1000,  # Inverse model needs more training
    learning_rate=0.001,
    print_every=100
)

# Plot Inverse Training Results
plt.figure(figsize=(10, 4))
plt.plot(loss_inverse_train, 'b-', label='Train Loss', alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.title('Inverse Controller Training History')
plt.legend()
plt.grid(True)
plt.yscale('log')
plt.tight_layout()
plt.show()

# ==========================================
# 7. CLOSED-LOOP SIMULATION
# ==========================================
print("\n" + "="*60)
print("CLOSED-LOOP SIMULATION")
print("="*60)

sim_steps = 500  # Test with 500 steps
time_sim = np.arange(sim_steps) * 0.1  # Assuming 0.1s timestep

# Generate target trajectory (realistic altitude change)
# Target: sinusoidal altitude change
target_altitude_change = 0.5 * np.sin(2 * np.pi * time_sim / 50)  # ±0.5 ft over 50 samples period
target_velocity = np.gradient(target_altitude_change, time_sim[1] - time_sim[0])

# Normalize target
target_norm = scaler_dy.fit_transform(target_velocity)

# Initialize memory buffers
u_history = [0.0, 0.0, 0.0]
dy_history = [0.0, 0.0, 0.0, 0.0]

actual_dy_output = []
control_signals = []
integral_error = 0.0
K_I = 0.2  # Integral gain (reduced for stability)

dt = time_sim[1] - time_sim[0] if len(time_sim) > 1 else 0.1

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
    integral_error = np.clip(integral_error, -2.0, 2.0)  # Anti-windup
    
    u_control = u_feedforward + K_I * integral_error
    
    # Saturation with smooth tanh
    u_control = np.tanh(u_control)
    
    # Low-pass filter for smoothing
    alpha = 0.7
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
print(f"\nClosed-Loop Performance:")
print(f"  RMSE: {closed_loop_rmse:.6f} feet/sample")

# ==========================================
# 8. VISUALIZATION
# ==========================================
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot 1: Tracking Performance
axes[0].plot(time_sim, target_real, 'r--', label='Target', linewidth=2)
axes[0].plot(time_sim, output_real, 'b-', label='Actual Output', alpha=0.8)
axes[0].set_ylabel('Delta Altitude (ft/sample)')
axes[0].set_title(f'Closed-Loop Tracking Performance (RMSE: {closed_loop_rmse:.6f})')
axes[0].legend()
axes[0].grid(True)

# Plot 2: Tracking Error
tracking_error = target_real - output_real
axes[1].plot(time_sim, tracking_error, 'g-', alpha=0.7)
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1].set_ylabel('Tracking Error (ft/sample)')
axes[1].set_title('Tracking Error Over Time')
axes[1].grid(True)

# Plot 3: Control Signal
axes[2].plot(time_sim, control_real, 'purple', linewidth=1.5)
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Control Signal (Pitch, deg)')
axes[2].set_title('Control Signal')
axes[2].grid(True)

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("SIMULATION COMPLETE")
print("="*60)