import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

os.makedirs("results", exist_ok=True)
d = pd.read_csv("data/seismogram_A.csv")
t, Z, N, E = d["time_s"].to_numpy(), d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
fs = 1.0 / (t[1] - t[0])
print(f"fs={fs:.1f} Hz | Duration={t[-1]:.1f} s | Samples={len(t)}")

# 1. Raw channels & Zoom 60s
fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, sig, name, col in zip(axes, [Z, N, E], ["Z", "N", "E"], ["navy", "darkgreen", "darkred"]):
    ax.plot(t, sig * 1e3, color=col, lw=0.7)
    ax.set_ylabel(f"{name} (mm/s)")
    ax.grid(True, ls="--", alpha=0.5)
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Seismogram A - Raw Ground Velocity")
plt.tight_layout(); plt.savefig("results/1_raw_channels.png"); plt.close()

mask60 = t <= 60.0
fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
for ax, sig, name in zip(axes, [Z, N, E], ["Z", "N", "E"]):
    ax.plot(t[mask60], sig[mask60] * 1e3, lw=0.7)
    ax.set_ylabel(f"{name} (mm/s)")
    ax.grid(True, ls="--", alpha=0.5)
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("First 60 s (Background Microseism Noise)")
plt.tight_layout(); plt.savefig("results/1_zoom_60s.png"); plt.close()

# 2. Spectrum
N_pts = len(Z)
freqs = np.fft.fftfreq(N_pts, d=1.0/fs)
amp = np.abs(np.fft.fft(Z)) / N_pts * 2
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(np.arange(N_pts), amp, lw=0.6); axes[0].set_title("FFT vs Index"); axes[0].set_xlabel("Index")
axes[1].plot(freqs, amp, lw=0.6, color="purple"); axes[1].set_title("FFT vs Frequency (Hz)"); axes[1].set_xlabel("Hz")
for ax in axes: ax.grid(True, ls="--", alpha=0.5)
plt.tight_layout(); plt.savefig("results/2a_fft_index_vs_freq.png"); plt.close()

fq = np.fft.fftfreq(mask60.sum(), d=1.0/fs)
amp_q = np.abs(np.fft.fft(Z[mask60])) / mask60.sum() * 2
plt.figure(figsize=(8, 5))
plt.loglog(freqs[freqs > 0], amp[freqs > 0], label="Whole record", alpha=0.8)
plt.loglog(fq[fq > 0], amp_q[fq > 0], label="First 60 s (noise)", alpha=0.85)
plt.axvline(0.5, color="red", ls="--"); plt.axvline(10.0, color="red", ls="--", label="0.5 - 10 Hz band")
plt.xlabel("Frequency (Hz)"); plt.ylabel("Amplitude (m/s)"); plt.legend(); plt.grid(True, which="both", ls="--", alpha=0.4)
plt.tight_layout(); plt.savefig("results/2b_loglog_spectrum.png"); plt.close()

# 3. Bandpass filter
print("3(a) np.allclose(ifft(fft(Z)).real, Z):", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1.0/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

Z_clean, N_clean, E_clean = bandpass(Z, fs, 0.5, 10.0), bandpass(N, fs, 0.5, 10.0), bandpass(E, fs, 0.5, 10.0)
plt.figure(figsize=(11, 4))
plt.plot(t, (Z - Z_clean) * 1e3, color="gray", lw=0.7)
plt.xlabel("Time (s)"); plt.ylabel("Removed (mm/s)"); plt.title("3(c) Removed Noise: Z - Z_clean"); plt.grid(True, ls="--", alpha=0.5)
plt.tight_layout(); plt.savefig("results/3c_removed_noise.png"); plt.close()

# 4. Envelopes
def envelope(x, fs, win_s):
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w)/w, mode="same")

env_Z = envelope(Z_clean, fs, 0.5)
env_H = envelope(np.sqrt(N_clean**2 + E_clean**2), fs, 0.5)
plt.figure(figsize=(11, 4.5))
for ws, col in [(0.05, "lightcoral"), (0.5, "navy"), (5.0, "darkorange")]:
    plt.plot(t, envelope(Z_clean, fs, ws) * 1e3, label=f"w = {ws} s", color=col, alpha=0.85)
plt.xlabel("Time (s)"); plt.ylabel("Envelope (mm/s)"); plt.title("4. Smoothing Window Comparison"); plt.legend(); plt.grid(True, ls="--", alpha=0.5)
plt.tight_layout(); plt.savefig("results/4_envelopes_windows.png"); plt.close()

# 5-8. Arrivals, Distance, Spectrogram, Magnitude
t_P = t[np.argmax(env_Z > 0.05 * np.max(env_Z))]
mask_S = t > (t_P + 2.0)
t_S = t[np.where(mask_S)[0][np.argmax(env_H[mask_S] > 0.10 * np.max(env_H))]]
peaks, _ = find_peaks(env_H, height=0.5 * np.max(env_H))
t_max_H = t[peaks[np.argmax(env_H[peaks])]]

fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
for ax, sig, name in zip(axes, [Z_clean, N_clean, E_clean], ["Z_clean", "N_clean", "E_clean"]):
    ax.plot(t, sig * 1e3, lw=0.7)
    ax.axvline(t_P, color="blue", ls="--", lw=1.5, label=f"t_P={t_P:.2f}s")
    ax.axvline(t_S, color="red", ls="--", lw=1.5, label=f"t_S={t_S:.2f}s")
    ax.set_ylabel(f"{name} (mm/s)"); ax.grid(True, ls="--", alpha=0.5)
axes[0].legend(); axes[-1].set_xlabel("Time (s)"); axes[0].set_title("5. Filtered Channels & Arrivals")
plt.tight_layout(); plt.savefig("results/5_arrivals.png"); plt.close()

v_P, v_S = 6.2, 3.6
factor = 1.0 / (1.0/v_S - 1.0/v_P)
R = (t_S - t_P) * factor
t0 = t_P - R / v_P
PGV = np.max(np.sqrt(N**2 + E**2)) * 100.0
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

f_sp, ts_sp, S_sp = spectrogram(Z, fs=fs, nperseg=256)
plt.figure(figsize=(11, 4.5))
plt.pcolormesh(ts_sp, f_sp, 10 * np.log10(S_sp + 1e-20), shading="gouraud", cmap="inferno")
plt.ylim(0, 10); plt.colorbar(label="dB"); plt.axvline(t_P, color="cyan", ls="--"); plt.axvline(t_S, color="lime", ls="--")
plt.xlabel("Time (s)"); plt.ylabel("Frequency (Hz)"); plt.title("7. Spectrogram of Raw Z (0-10 Hz)")
plt.tight_layout(); plt.savefig("results/7_spectrogram.png"); plt.close()

print(f"5. t_P={t_P:.2f}s | t_S={t_S:.2f}s | Peak_H={t_max_H:.2f}s")
print(f"6. R={R:.2f} km (+/- {factor:.2f} km per 1s) | Origin t0={t0:.2f}s")
print(f"8. PGV={PGV:.4f} cm/s | M={M:.2f}")