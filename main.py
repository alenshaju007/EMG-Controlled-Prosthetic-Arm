import serial
import numpy as np
import joblib
from scipy.signal import welch

# ---------------------------
# SETTINGS
# ---------------------------
PORT = "COM6"          # Change if needed
BAUD = 115200
WINDOW_SIZE = 200      # Number of samples per prediction
FS = 1000              # Sampling frequency (Hz)

# ---------------------------
# LOAD MODEL & SCALER
# ---------------------------
model = joblib.load("emg_model.pkl")
scaler = joblib.load("emg_scaler.pkl")

# ---------------------------
# FEATURE FUNCTIONS
# ---------------------------
def extract_features(signal):

    signal = np.array(signal)

    # ---- Time Domain Features ----
    mav = np.mean(np.abs(signal))
    rms = np.sqrt(np.mean(signal**2))
    wl = np.sum(np.abs(np.diff(signal)))
    zc = np.sum(np.diff(np.sign(signal)) != 0)

    # ---- Frequency Domain Features ----
    freqs, psd = welch(signal, fs=FS)

    mean_freq = np.sum(freqs * psd) / np.sum(psd)

    cumulative_power = np.cumsum(psd)
    median_freq = freqs[np.where(cumulative_power >= cumulative_power[-1] / 2)[0][0]]

    total_power = np.sum(psd)

    return [mav, rms, wl, zc, mean_freq, median_freq, total_power]

# ---------------------------
# SERIAL CONNECTION
# ---------------------------
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    print("Connected to", PORT)
except:
    print("ERROR: Could not open port")
    exit()

print("EMG Live Prediction Started...\n")

buffer = []

# ---------------------------
# MAIN LOOP
# ---------------------------
while True:
    try:
        line = ser.readline().decode().strip()

        if not line:
            continue

        # Print raw value (for debugging)
        print("RAW:", line)

        value = float(line)
        buffer.append(value)

        if len(buffer) >= WINDOW_SIZE:

            features = extract_features(buffer)

            features_scaled = scaler.transform([features])

            prediction = model.predict(features_scaled)

            print("Prediction:", prediction[0])
            print("----------------------------------")

            buffer = []

    except Exception as e:
        print("Error:", e)

