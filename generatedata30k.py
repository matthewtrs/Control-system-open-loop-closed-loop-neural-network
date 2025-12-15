import numpy as np
import pandas as pd

# jumlah data
N = 30000

# generate input x(k) random antara -1 sampai 1
x = np.random.uniform(-1, 1, N)

# inisialisasi y(k)
y = np.zeros(N)

# kondisi awal
y[0] = 0.0
x_prev = 0.0

# generate data
for k in range(1, N):
    y[k] = (1 / (1 + y[k-1])**2) + 0.25 * x[k] - 0.3 * x_prev
    x_prev = x[k]

# simpan ke DataFrame
df = pd.DataFrame({
    "x_k": x,
    "y_k": y
})

# simpan ke CSV (opsional)
df.to_csv("generated_data_30000.csv", index=False)

print(df.head())
