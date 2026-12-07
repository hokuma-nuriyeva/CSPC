import os
import numpy as np
import pandas as pd

def bandpass(x, fs, a=0.5, b=10.0):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

def envelope(x, fs, win_s=0.5):
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t, Z, N, E = d["time_s"].to_numpy(), d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    Z_c, N_c, E_c = bandpass(Z, fs), bandpass(N, fs), bandpass(E, fs)
    env_Z = envelope(Z_c, fs)
    env_H = envelope(np.sqrt(N_c**2 + E_c**2), fs)

    t_P = float(t[np.argmax(env_Z > 0.05 * np.max(env_Z))])
    mask_S = t > (t_P + 2.0)
    t_S = float(t[np.where(mask_S)[0][np.argmax(env_H[mask_S] > 0.10 * np.max(env_H))]])

    v_P, v_S = 6.2, 3.6
    R = (t_S - t_P) / (1.0 / v_S - 1.0 / v_P)
    PGV = float(np.max(np.sqrt(N**2 + E**2)) * 100.0)
    M = float((np.log10(PGV) + np.log10(R) + 1.0) / 0.55)

    return {
        "record": os.path.basename(csv_file),
        "t_P": round(t_P, 2),
        "t_S": round(t_S, 2),
        "R_km": round(R, 2),
        "PGV_cm_s": round(PGV, 4),
        "M": round(M, 2),
    }

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame([analyse("data/seismogram_A.csv"), analyse("data/seismogram_B.csv")])
    df.to_csv("results/events.csv", index=False)
    print(df.to_string(index=False))