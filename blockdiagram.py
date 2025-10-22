import math, random

# --- Fungsi aktivasi ---
def tanh(x):
    return math.tanh(x)
def tanh_deriv(x):
    return 1 - math.tanh(x)**2

# --- Inisialisasi bobot ---
w = {
    "w11": random.uniform(-1,1), "w21": random.uniform(-1,1), "w31": random.uniform(-1,1),
    "w12": random.uniform(-1,1), "w22": random.uniform(-1,1), "w32": random.uniform(-1,1),
    "w1o": random.uniform(-1,1), "w2o": random.uniform(-1,1)
}
b = {"b1": 0, "b2": 0, "bo": 0}
lr = 0.01

# --- Satu iterasi training contoh ---
def train_one(x1, x2, x3, y_true):
    # Forward pass
    h1_in = w["w11"]*x1 + w["w21"]*x2 + w["w31"]*x3 + b["b1"]
    h2_in = w["w12"]*x1 + w["w22"]*x2 + w["w32"]*x3 + b["b2"]
    h1 = tanh(h1_in)
    h2 = tanh(h2_in)
    y_pred = w["w1o"]*h1 + w["w2o"]*h2 + b["bo"]
    
    # Error
    error = y_pred - y_true
    
    # Backprop
    δ_output = error
    dw1o = δ_output * h1
    dw2o = δ_output * h2
    dbo  = δ_output

    δ_h1 = δ_output * w["w1o"] * tanh_deriv(h1_in)
    δ_h2 = δ_output * w["w2o"] * tanh_deriv(h2_in)

    dw11 = δ_h1 * x1
    dw21 = δ_h1 * x2
    dw31 = δ_h1 * x3
    db1  = δ_h1

    dw12 = δ_h2 * x1
    dw22 = δ_h2 * x2
    dw32 = δ_h2 * x3
    db2  = δ_h2

    # Update bobot
    w["w11"] -= lr * dw11
    w["w21"] -= lr * dw21
    w["w31"] -= lr * dw31
    b["b1"]  -= lr * db1

    w["w12"] -= lr * dw12
    w["w22"] -= lr * dw22
    w["w32"] -= lr * dw32
    b["b2"]  -= lr * db2

    w["w1o"] -= lr * dw1o
    w["w2o"] -= lr * dw2o
    b["bo"]  -= lr * dbo
    
    return y_pred, error**2  # Output dan MSE

# Contoh input:
for epoch in range(5):
    y_pred, mse = train_one(0.5, 0.2, -0.1, 0.8)
    print(f"Epoch {epoch}: Pred={y_pred:.3f}, MSE={mse:.5f}")
