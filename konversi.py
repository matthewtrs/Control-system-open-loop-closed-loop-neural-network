import pandas as pd
import numpy as np

# 1. Baca Output Controller
# Format saat ini: [Target_Altitude, Pitch_Command]
df = pd.read_csv("control_signal_output.txt", comment='#')

# Rename kolom biar jelas (sesuai header file txt)
df.columns = ["Target_Altitude", "Pitch_Command"]

print("--- Data Controller (Sebelum) ---")
print(df.head())

# 2. TUKAR POSISI KOLOM
# Agar sesuai format Plant: [Pitch, Altitude]
# Kita anggap 'Target_Altitude' ini sebagai 'Altitude' yang terjadi (ideal)
df_fixed = df[["Pitch_Command", "Target_Altitude"]]

# Rename agar persis file asli
df_fixed.columns = ["pitch_deg", "altitude_ft"]

print("\n--- Data Siap Pakai untuk Plant (Sesudah) ---")
print(df_fixed.head())

# 3. Simpan sebagai CSV baru untuk Input Plant
output_filename = "simulation_input_ready.csv"
df_fixed.to_csv(output_filename, index=False)

print(f"\n[SUKSES] File '{output_filename}' telah dibuat.")
print("Sekarang formatnya: Pitch (Kolom 1), Altitude (Kolom 2).")
print("Kamu bisa pakai file ini sebagai input untuk Script Plant Identification.")