import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# CONFIGURATION
# ==========================================
FILE_PATH = "cessna_pitch_altitude.csv"

def generate_dummy_data():
    """Generate realistic dummy dataset"""
    if not os.path.exists(FILE_PATH):
        print("Creating dummy dataset...")
        n_samples = 32000
        t = np.linspace(0, 320, n_samples)
        
        pitch = 1.2 + 0.3 * np.sin(0.05 * t) + 0.1 * np.sin(0.2 * t) + np.random.normal(0, 0.05, n_samples)
        pitch = np.clip(pitch, 0.5, 2.0)
        
        altitude = np.zeros(n_samples)
        altitude[0] = 40.5
        
        for i in range(1, n_samples):
            delta = (pitch[i] - 1.2) * 0.01 + np.random.normal(0, 0.001)
            altitude[i] = altitude[i-1] + delta
            altitude[i] = np.clip(altitude[i], 39.5, 41.5)
            
        df = pd.DataFrame({'pitch_deg': pitch, 'altitude_ft': altitude})
        df.to_csv(FILE_PATH, index=False)
        print(f"Dataset created: {FILE_PATH}")

generate_dummy_data()

# ==========================================
# NEURAL NETWORK WITH IMPROVEMENTS
# ==========================================
class BPNN_Improved:
    def __init__(self, input_size, hidden_size, output_size, activation='tanh'):
        np.random.seed(42)
        
        self.activation_type = activation
        
        # Xavier/He initialization
        if activation == 'relu':
            # He initialization for ReLU
            self.w1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
            self.w2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        else:
            # Xavier initialization for tanh
            limit = np.sqrt(6 / (input_size + hidden_size))
            self.w1 = np.random.uniform(-limit, limit, (input_size, hidden_size))
            limit_out = np.sqrt(6 / (hidden_size + output_size))
            self.w2 = np.random.uniform(-limit_out, limit_out, (hidden_size, output_size))
        
        self.b1 = np.zeros((1, hidden_size))
        self.b2 = np.zeros((1, output_size))
        
        # Momentum terms
        self.v_w1 = np.zeros_like(self.w1)
        self.v_b1 = np.zeros_like(self.b1)
        self.v_w2 = np.zeros_like(self.w2)
        self.v_b2 = np.zeros_like(self.b2)

    def activation(self, x):
        if self.activation_type == 'relu':
            return np.maximum(0, x)
        else:
            return np.tanh(x)
    
    def activation_derivative(self, x):
        if self.activation_type == 'relu':
            return (x > 0).astype(float)
        else:
            return 1.0 - np.tanh(x)**2

    def forward(self, X):
        self.input_layer = X
        self.hidden_input = np.dot(X, self.w1) + self.b1
        self.hidden_output = self.activation(self.hidden_input)
        self.final_output = np.dot(self.hidden_output, self.w2) + self.b2
        return self.final_output

    def train_sgd_momentum(self, X_train, y_train, X_val=None, y_val=None, 
                          epochs=1000, learning_rate=0.001, momentum=0.9, 
                          print_every=100):
        """SGD with momentum for faster convergence"""
        train_loss_history = []
        val_loss_history = []
        n_samples = X_train.shape[0]
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 50

        for epoch in range(epochs):
            total_error = 0
            
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            for i in range(n_samples):
                x_single = X_shuffled[i:i+1]
                y_target = y_shuffled[i:i+1]
                
                # Forward pass
                h_in = np.dot(x_single, self.w1) + self.b1
                h_out = self.activation(h_in)
                out = np.dot(h_out, self.w2) + self.b2
                
                # Calculate error
                error = y_target - out
                total_error += error[0][0]**2
                
                # Backward pass
                delta_output = 2 * error
                d_act = self.activation_derivative(h_in)
                delta_hidden = np.dot(delta_output, self.w2.T) * d_act
                
                # Compute gradients
                grad_w2 = np.dot(h_out.T, delta_output)
                grad_b2 = delta_output
                grad_w1 = np.dot(x_single.T, delta_hidden)
                grad_b1 = delta_hidden
                
                # Update with momentum
                self.v_w2 = momentum * self.v_w2 + learning_rate * grad_w2
                self.v_b2 = momentum * self.v_b2 + learning_rate * grad_b2
                self.v_w1 = momentum * self.v_w1 + learning_rate * grad_w1
                self.v_b1 = momentum * self.v_b1 + learning_rate * grad_b1
                
                self.w2 += self.v_w2
                self.b2 += self.v_b2
                self.w1 += self.v_w1
                self.b1 += self.v_b1
            
            # Calculate losses
            avg_train_mse = total_error / n_samples
            train_loss_history.append(avg_train_mse)
            
            if X_val is not None and y_val is not None:
                val_pred = self.forward(X_val)
                val_mse = np.mean((y_val - val_pred)**2)
                val_loss_history.append(val_mse)
                
                # Early stopping
                if val_mse < best_val_loss:
                    best_val_loss = val_mse
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            
            if epoch % print_every == 0:
                if X_val is not None:
                    print(f"Epoch {epoch}/{epochs}, Train MSE: {avg_train_mse:.6f}, Val MSE: {val_mse:.6f}")
                else:
                    print(f"Epoch {epoch}/{epochs}, Train MSE: {avg_train_mse:.6f}")
                
        return train_loss_history, val_loss_history

# ==========================================
# PREPROCESSING
# ==========================================
class RobustNormalizer:
    """Normalizer with outlier handling"""
    def __init__(self, min_val=-1, max_val=1, clip_percentile=99):
        self.min_val = min_val
        self.max_val = max_val
        self.clip_percentile = clip_percentile
        self.data_min = None
        self.data_max = None
        self.data_mean = None
        self.data_std = None

    def fit_transform(self, data):
        # Clip outliers
        lower = np.percentile(data, 100 - self.clip_percentile)
        upper = np.percentile(data, self.clip_percentile)
        data_clipped = np.clip(data, lower, upper)
        
        self.data_min = np.min(data_clipped)
        self.data_max = np.max(data_clipped)
        self.data_mean = np.mean(data_clipped)
        self.data_std = np.std(data_clipped)
        
        if abs(self.data_max - self.data_min) < 1e-10:
            return np.zeros_like(data)
        
        scaled = (data - self.data_min) / (self.data_max - self.data_min)
        return scaled * (self.max_val - self.min_val) + self.min_val

    def inverse_transform(self, data):
        if abs(self.data_max - self.data_min) < 1e-10:
            return np.full_like(data, self.data_min)
        scaled = (data - self.min_val) / (self.max_val - self.min_val)
        return scaled * (self.data_max - self.data_min) + self.data_min

# ==========================================
# LOAD DATA
# ==========================================
print("\n--- Loading Data ---")
df = pd.read_csv(FILE_PATH)
print(f"Loaded {len(df)} samples")

raw_pitch = df['pitch_deg'].values
raw_altitude = df['altitude_ft'].values

print(f"\nData ranges:")
print(f"  Pitch: [{raw_pitch.min():.4f}, {raw_pitch.max():.4f}] deg")
print(f"  Altitude: [{raw_altitude.min():.4f}, {raw_altitude.max():.4f}] ft")

# ==========================================
# IMPROVED WINDOWING FOR NON-DELTA
# ==========================================
def create_nondelta_dataset(pitch, altitude, window_size=5):
    """
    Create dataset for direct altitude prediction
    
    Features: pitch[k], pitch[k-1], ..., pitch[k-n], altitude[k-1], ..., altitude[k-n]
    Target: altitude[k]
    
    Longer window helps capture cumulative effects
    """
    X, Y = [], []
    
    for k in range(window_size, len(pitch)):
        # Include more history for non-delta prediction
        features = []
        
        # Current and past pitch values
        for i in range(window_size + 1):
            features.append(pitch[k - i])
        
        # Past altitude values (not current!)
        for i in range(1, window_size + 1):
            features.append(altitude[k - i])
        
        X.append(features)
        Y.append([altitude[k]])
    
    return np.array(X), np.array(Y)

# Normalize
scaler_pitch = RobustNormalizer()
scaler_altitude = RobustNormalizer()

pitch_norm = scaler_pitch.fit_transform(raw_pitch)
altitude_norm = scaler_altitude.fit_transform(raw_altitude)

# Create dataset with larger window
window_size = 5
X, Y = create_nondelta_dataset(pitch_norm, altitude_norm, window_size=window_size)

print(f"\nDataset created:")
print(f"  Samples: {len(X)}")
print(f"  Features per sample: {X.shape[1]} (pitch history + altitude history)")

# Split data
split_idx = int(0.8 * len(X))
X_train = X[:split_idx]
X_val = X[split_idx:]
Y_train = Y[:split_idx]
Y_val = Y[split_idx:]

print(f"  Training: {len(X_train)}, Validation: {len(X_val)}")

# ==========================================
# TRAIN MODEL
# ==========================================
print("\n" + "="*60)
print("TRAINING NON-DELTA MODEL (IMPROVED)")
print("="*60)

# Larger network for non-delta prediction
nn_model = BPNN_Improved(
    input_size=X.shape[1], 
    hidden_size=20,  # Increased from 12
    output_size=1,
    activation='tanh'
)

loss_train, loss_val = nn_model.train_sgd_momentum(
    X_train, Y_train,
    X_val, Y_val,
    epochs=500,
    learning_rate=0.003,
    momentum=0.9,
    print_every=50
)

# ==========================================
# EVALUATE
# ==========================================
pred_val = nn_model.forward(X_val)

# Normalized RMSE
rmse_norm = np.sqrt(np.mean((Y_val - pred_val)**2))

# Real-scale RMSE
y_val_real = scaler_altitude.inverse_transform(Y_val.flatten())
pred_val_real = scaler_altitude.inverse_transform(pred_val.flatten())
rmse_real = np.sqrt(np.mean((y_val_real - pred_val_real)**2))

print(f"\nModel Performance:")
print(f"  Normalized RMSE: {rmse_norm:.6f}")
print(f"  Real-scale RMSE: {rmse_real:.6f} ft")
print(f"  Relative Error: {(rmse_real / np.mean(y_val_real)) * 100:.2f}%")

# ==========================================
# VISUALIZATION
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Training history
axes[0, 0].plot(loss_train, 'b-', label='Train Loss', alpha=0.7)
axes[0, 0].plot(loss_val, 'r-', label='Val Loss', alpha=0.7)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('MSE')
axes[0, 0].set_title('Non-Delta Model Training History (Improved)')
axes[0, 0].legend()
axes[0, 0].grid(True)
axes[0, 0].set_yscale('log')

# Plot 2: Predictions (zoomed)
plot_samples = min(500, len(Y_val))
axes[0, 1].plot(y_val_real[:plot_samples], 'r--', label='Actual', linewidth=2, alpha=0.6)
axes[0, 1].plot(pred_val_real[:plot_samples], 'b-', label='Predicted', alpha=0.7)
axes[0, 1].set_xlabel('Sample')
axes[0, 1].set_ylabel('Altitude (ft)')
axes[0, 1].set_title(f'Predictions (RMSE: {rmse_real:.6f} ft)')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Plot 3: Error distribution
error = y_val_real - pred_val_real
axes[1, 0].hist(error, bins=50, alpha=0.7, color='green', edgecolor='black')
axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Prediction Error (ft)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title(f'Error Distribution (Mean: {np.mean(error):.6f}, Std: {np.std(error):.6f})')
axes[1, 0].grid(True)

# Plot 4: Scatter plot
axes[1, 1].scatter(y_val_real[:plot_samples], pred_val_real[:plot_samples], 
                   alpha=0.3, s=10)
axes[1, 1].plot([y_val_real.min(), y_val_real.max()], 
                [y_val_real.min(), y_val_real.max()], 
                'r--', linewidth=2, label='Perfect Prediction')
axes[1, 1].set_xlabel('Actual Altitude (ft)')
axes[1, 1].set_ylabel('Predicted Altitude (ft)')
axes[1, 1].set_title('Actual vs Predicted')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

# ==========================================
# COMPARISON METRICS
# ==========================================
print("\n" + "="*60)
print("DETAILED PERFORMANCE METRICS")
print("="*60)
print(f"Mean Absolute Error (MAE): {np.mean(np.abs(error)):.6f} ft")
print(f"Max Error: {np.max(np.abs(error)):.6f} ft")
print(f"R² Score: {1 - (np.sum(error**2) / np.sum((y_val_real - np.mean(y_val_real))**2)):.4f}")
print(f"\nPrediction Statistics:")
print(f"  Actual range: [{y_val_real.min():.4f}, {y_val_real.max():.4f}] ft")
print(f"  Predicted range: [{pred_val_real.min():.4f}, {pred_val_real.max():.4f}] ft")
print(f"  Actual mean: {np.mean(y_val_real):.4f} ft")
print(f"  Predicted mean: {np.mean(pred_val_real):.4f} ft")


# ==========================================
# CLOSED-LOOP VALIDATION WITH SINUSOIDAL REFERENCE
# ==========================================
print("\n" + "="*60)
print("CLOSED-LOOP VALIDATION: SINUSOIDAL REFERENCE TRACKING")
print("="*60)
print("Objective: Evaluate dynamic performance of Inverse Neural Network")
print("           controller in tracking continuous periodic reference signals")
print("           representing alternating 'climb' and 'descend' maneuvers")
print("="*60)

# First, train Inverse Controller Model (if not already done)
print("\n--- Training Inverse Controller Model ---")

def create_inverse_dataset(pitch, altitude, window_size=5):
    """
    Create inverse model dataset
    Features: altitude[k], altitude[k-1], ..., pitch[k-1], ...
    Target: pitch[k]
    """
    X_inv, Y_inv = [], []
    
    for k in range(window_size, len(pitch)):
        features = []
        
        # Current and past altitude values
        for i in range(window_size + 1):
            features.append(altitude[k - i])
        
        # Past pitch values (not current!)
        for i in range(1, window_size + 1):
            features.append(pitch[k - i])
        
        X_inv.append(features)
        Y_inv.append([pitch[k]])
    
    return np.array(X_inv), np.array(Y_inv)

# Create inverse model dataset
X_inv, Y_inv = create_inverse_dataset(pitch_norm, altitude_norm, window_size=window_size)

# Split for inverse model
X_inv_train = X_inv[:split_idx]
Y_inv_train = Y_inv[:split_idx]

# Train inverse controller
nn_inverse = BPNN_Improved(
    input_size=X_inv.shape[1],
    hidden_size=20,
    output_size=1,
    activation='tanh'
)

loss_inv_train, loss_inv_val = nn_inverse.train_sgd_momentum(
    X_inv_train, Y_inv_train,
    epochs=500,
    learning_rate=0.003,
    momentum=0.9,
    print_every=100
)

print(f"✅ Inverse controller training completed")

# ==========================================
# SINUSOIDAL REFERENCE SIGNAL GENERATION
# ==========================================
print("\n--- Generating Sinusoidal Reference Trajectory ---")

# Simulation parameters
sim_duration = 100  # seconds
dt = 0.1  # sampling time (s)
sim_steps = int(sim_duration / dt)
time_sim = np.arange(sim_steps) * dt

# Multiple sinusoidal reference signals with different characteristics
# Reference 1: Low frequency (long period climb/descend)
freq1 = 0.05  # Hz (20 second period)
amplitude1 = 50  # ft
ref_altitude_1 = 320 + amplitude1 * np.sin(2 * np.pi * freq1 * time_sim)

# Reference 2: Medium frequency
freq2 = 0.1  # Hz (10 second period)
amplitude2 = 30  # ft
ref_altitude_2 = 320 + amplitude2 * np.sin(2 * np.pi * freq2 * time_sim)

# Reference 3: Combined frequencies (more realistic)
ref_altitude_combined = 320 + 40 * np.sin(2 * np.pi * 0.05 * time_sim) + \
                        15 * np.sin(2 * np.pi * 0.15 * time_sim)

print(f"Simulation duration: {sim_duration} s")
print(f"Sampling time: {dt} s")
print(f"Total steps: {sim_steps}")
print(f"\nReference signals generated:")
print(f"  1. Low freq (0.05 Hz): ±{amplitude1} ft, period=20s")
print(f"  2. Medium freq (0.1 Hz): ±{amplitude2} ft, period=10s")
print(f"  3. Combined multi-frequency signal")

# ==========================================
# CLOSED-LOOP SIMULATION FUNCTION
# ==========================================
def simulate_closed_loop(ref_altitude, nn_plant, nn_inverse, scaler_altitude, scaler_pitch,
                        dt, K_I=0.3, K_D=0.1, filter_alpha=0.7):
    """
    Closed-loop simulation with inverse controller + feedback
    
    Parameters:
    - ref_altitude: Reference trajectory (real units)
    - nn_plant: Trained plant model
    - nn_inverse: Trained inverse controller
    - K_I: Integral gain
    - K_D: Derivative gain
    - filter_alpha: Low-pass filter coefficient
    """
    sim_steps = len(ref_altitude)
    
    # Normalize reference
    ref_norm = scaler_altitude.fit_transform(ref_altitude)
    
    # Initialize history buffers (normalized)
    pitch_history = [0.0] * (window_size + 1)
    altitude_history = [ref_norm[0]] * (window_size + 1)
    
    # Storage
    actual_altitude = [ref_norm[0]]
    control_signals = []
    tracking_errors = []
    
    # Controller states
    integral_error = 0.0
    prev_error = 0.0
    
    for k in range(1, sim_steps):
        # Current reference
        ref_k = ref_norm[k]
        
        # === INVERSE CONTROLLER (Feedforward) ===
        inv_features = altitude_history[:window_size+1] + pitch_history[1:window_size+1]
        inv_input = np.array([inv_features])
        pitch_ff = nn_inverse.forward(inv_input)[0][0]
        
        # === FEEDBACK CONTROLLER ===
        error = ref_k - altitude_history[0]
        tracking_errors.append(error)
        
        # Integral term with anti-windup
        integral_error += error * dt
        integral_error = np.clip(integral_error, -2.0, 2.0)
        
        # Derivative term
        derivative = (error - prev_error) / dt
        prev_error = error
        
        # PID feedback
        pitch_fb = K_I * integral_error + K_D * derivative
        
        # Combined control signal
        pitch_control = pitch_ff + pitch_fb
        
        # Saturation
        pitch_control = np.tanh(pitch_control)
        
        # Low-pass filter
        pitch_control = filter_alpha * pitch_history[0] + (1 - filter_alpha) * pitch_control
        
        control_signals.append(pitch_control)
        
        # === PLANT MODEL (System Response) ===
        plant_features = [pitch_control] + pitch_history[:window_size] + altitude_history[:window_size]
        plant_input = np.array([plant_features])
        altitude_next = nn_model.forward(plant_input)[0][0]
        
        # Update history
        pitch_history = [pitch_control] + pitch_history[:-1]
        altitude_history = [altitude_next] + altitude_history[:-1]
        actual_altitude.append(altitude_next)
    
    # Denormalize
    ref_real = scaler_altitude.inverse_transform(ref_norm)
    actual_real = scaler_altitude.inverse_transform(np.array(actual_altitude))
    control_real = scaler_pitch.inverse_transform(np.array(control_signals))
    
    return ref_real, actual_real, control_real, tracking_errors

# ==========================================
# RUN SIMULATIONS
# ==========================================
print("\n--- Running Closed-Loop Simulations ---")

# Simulation 1: Low frequency
print("  Simulating Reference 1 (Low Frequency)...")
ref1_real, actual1, control1, error1 = simulate_closed_loop(
    ref_altitude_1, nn_model, nn_inverse, scaler_altitude, scaler_pitch, dt
)

# Simulation 2: Medium frequency
print("  Simulating Reference 2 (Medium Frequency)...")
ref2_real, actual2, control2, error2 = simulate_closed_loop(
    ref_altitude_2, nn_model, nn_inverse, scaler_altitude, scaler_pitch, dt
)

# Simulation 3: Combined
print("  Simulating Reference 3 (Multi-Frequency)...")
ref3_real, actual3, control3, error3 = simulate_closed_loop(
    ref_altitude_combined, nn_model, nn_inverse, scaler_altitude, scaler_pitch, dt
)

# ==========================================
# PERFORMANCE METRICS
# ==========================================
def calculate_metrics(reference, actual, time):
    """Calculate tracking performance metrics"""
    error = reference - actual
    rmse = np.sqrt(np.mean(error**2))
    mae = np.mean(np.abs(error))
    max_error = np.max(np.abs(error))
    
    # Settling time (time to stay within 5% of reference)
    threshold = 0.05 * (np.max(reference) - np.min(reference))
    settled = np.abs(error) < threshold
    try:
        settling_idx = np.where(settled[int(0.1*len(settled)):])[0][0]  # After 10% of simulation
        settling_time = time[settling_idx + int(0.1*len(settled))]
    except:
        settling_time = time[-1]
    
    # Overshoot
    overshoot = (np.max(actual) - np.max(reference)) / np.max(reference) * 100
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'Max Error': max_error,
        'Settling Time': settling_time,
        'Overshoot': overshoot
    }

metrics1 = calculate_metrics(ref1_real[1:], actual1[1:], time_sim[1:])
metrics2 = calculate_metrics(ref2_real[1:], actual2[1:], time_sim[1:])
metrics3 = calculate_metrics(ref3_real[1:], actual3[1:], time_sim[1:])

print("\n" + "="*60)
print("TRACKING PERFORMANCE METRICS")
print("="*60)

print("\n📊 Reference 1 (Low Frequency - 0.05 Hz):")
for key, value in metrics1.items():
    print(f"  {key}: {value:.4f}")

print("\n📊 Reference 2 (Medium Frequency - 0.1 Hz):")
for key, value in metrics2.items():
    print(f"  {key}: {value:.4f}")

print("\n📊 Reference 3 (Multi-Frequency Combined):")
for key, value in metrics3.items():
    print(f"  {key}: {value:.4f}")

# ==========================================
# VISUALIZATION
# ==========================================
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

# Row 1: Trajectory tracking for all three references
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(time_sim, ref1_real, 'r--', label='Reference', linewidth=2)
ax1.plot(time_sim[1:], actual1[1:], 'b-', label='Actual', alpha=0.8)
ax1.set_ylabel('Altitude (ft)')
ax1.set_title(f'Low Freq (0.05 Hz)\nRMSE: {metrics1["RMSE"]:.3f} ft')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(time_sim, ref2_real, 'r--', label='Reference', linewidth=2)
ax2.plot(time_sim[1:], actual2[1:], 'b-', label='Actual', alpha=0.8)
ax2.set_ylabel('Altitude (ft)')
ax2.set_title(f'Medium Freq (0.1 Hz)\nRMSE: {metrics2["RMSE"]:.3f} ft')
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(time_sim, ref3_real, 'r--', label='Reference', linewidth=2)
ax3.plot(time_sim[1:], actual3[1:], 'b-', label='Actual', alpha=0.8)
ax3.set_ylabel('Altitude (ft)')
ax3.set_title(f'Multi-Frequency\nRMSE: {metrics3["RMSE"]:.3f} ft')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Row 2: Tracking errors
ax4 = fig.add_subplot(gs[1, 0])
ax4.plot(time_sim[1:], ref1_real[1:] - actual1[1:], 'g-', alpha=0.7)
ax4.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax4.set_ylabel('Error (ft)')
ax4.set_title('Tracking Error')
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(gs[1, 1])
ax5.plot(time_sim[1:], ref2_real[1:] - actual2[1:], 'g-', alpha=0.7)
ax5.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax5.set_ylabel('Error (ft)')
ax5.set_title('Tracking Error')
ax5.grid(True, alpha=0.3)

ax6 = fig.add_subplot(gs[1, 2])
ax6.plot(time_sim[1:], ref3_real[1:] - actual3[1:], 'g-', alpha=0.7)
ax6.axhline(y=0, color='k', linestyle='--', alpha=0.3)
ax6.set_ylabel('Error (ft)')
ax6.set_title('Tracking Error')
ax6.grid(True, alpha=0.3)

# Row 3: Control signals
ax7 = fig.add_subplot(gs[2, 0])
ax7.plot(time_sim[1:], control1, 'purple', linewidth=1.2)
ax7.set_ylabel('Pitch (deg)')
ax7.set_title('Control Signal')
ax7.grid(True, alpha=0.3)

ax8 = fig.add_subplot(gs[2, 1])
ax8.plot(time_sim[1:], control2, 'purple', linewidth=1.2)
ax8.set_ylabel('Pitch (deg)')
ax8.set_title('Control Signal')
ax8.grid(True, alpha=0.3)

ax9 = fig.add_subplot(gs[2, 2])
ax9.plot(time_sim[1:], control3, 'purple', linewidth=1.2)
ax9.set_ylabel('Pitch (deg)')
ax9.set_title('Control Signal')
ax9.grid(True, alpha=0.3)

# Row 4: Phase portraits (Altitude vs Pitch)
ax10 = fig.add_subplot(gs[3, 0])
ax10.plot(ref1_real[1:], control1, 'b-', alpha=0.5, linewidth=0.8)
ax10.set_xlabel('Altitude (ft)')
ax10.set_ylabel('Pitch (deg)')
ax10.set_title('Phase Portrait')
ax10.grid(True, alpha=0.3)

ax11 = fig.add_subplot(gs[3, 1])
ax11.plot(ref2_real[1:], control2, 'b-', alpha=0.5, linewidth=0.8)
ax11.set_xlabel('Altitude (ft)')
ax11.set_ylabel('Pitch (deg)')
ax11.set_title('Phase Portrait')
ax11.grid(True, alpha=0.3)

ax12 = fig.add_subplot(gs[3, 2])
ax12.plot(ref3_real[1:], control3, 'b-', alpha=0.5, linewidth=0.8)
ax12.set_xlabel('Altitude (ft)')
ax12.set_ylabel('Pitch (deg)')
ax12.set_title('Phase Portrait')
ax12.grid(True, alpha=0.3)

fig.suptitle('Closed-Loop Validation: Sinusoidal Reference Tracking', 
             fontsize=14, fontweight='bold', y=0.995)
plt.show()

# ==========================================
# SUMMARY COMPARISON TABLE
# ==========================================
print("\n" + "="*60)
print("COMPARATIVE PERFORMANCE SUMMARY")
print("="*60)

comparison_data = {
    'Reference Type': ['Low Freq (0.05 Hz)', 'Medium Freq (0.1 Hz)', 'Multi-Frequency'],
    'Period (s)': [20, 10, 'Mixed'],
    'RMSE (ft)': [metrics1['RMSE'], metrics2['RMSE'], metrics3['RMSE']],
    'MAE (ft)': [metrics1['MAE'], metrics2['MAE'], metrics3['MAE']],
    'Max Error (ft)': [metrics1['Max Error'], metrics2['Max Error'], metrics3['Max Error']],
    'Settling Time (s)': [metrics1['Settling Time'], metrics2['Settling Time'], metrics3['Settling Time']]
}

comparison_df = pd.DataFrame(comparison_data)
print("\n")
print(comparison_df.to_string(index=False))

print("\n" + "="*60)
print("CLOSED-LOOP VALIDATION COMPLETED")
print("="*60)