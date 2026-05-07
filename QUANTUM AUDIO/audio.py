# -*- coding: utf-8 -*-
#!/usr/bin/env python3

import os
import io
import cv2
import time
import struct
import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage, ImageTk
from pqcrypto.kem import mceliece348864 as kem
from tkinter import *
from tkinter import filedialog, messagebox, ttk

UPLOAD_DIR = "secure_audio_system"
os.makedirs(UPLOAD_DIR, exist_ok=True)
TARGET_SR = 22050

###############################################################################
# ================= AUDIO PROCESSING PIPELINE =================
###############################################################################

def step_load(audio_path):
    t0 = time.perf_counter()
    y, sr = librosa.load(audio_path, sr=None, mono=False)
    elapsed = time.perf_counter() - t0
    channels = y.shape[0] if y.ndim == 2 else 1
    duration = librosa.get_duration(y=y if y.ndim == 1 else y[0], sr=sr)
    info = {
        "Sample Rate":   f"{sr} Hz",
        "Channels":      str(channels),
        "Duration":      f"{duration:.3f} sec",
        "Samples":       str(y.shape[-1]),
        "dtype":         str(y.dtype),
        "Processing Time": f"{elapsed*1000:.2f} ms",
    }
    print(f"[LOAD] sr={sr}, shape={y.shape}, time={elapsed*1000:.2f}ms")
    return y, sr, info, elapsed

def step_resample(y, sr, target_sr=TARGET_SR):
    t0 = time.perf_counter()
    if sr == target_sr:
        elapsed = time.perf_counter() - t0
        info = {"Status": "Skipped (already at target)", "Sample Rate": f"{sr} Hz",
                "Processing Time": f"{elapsed*1000:.2f} ms"}
        return y, sr, info, elapsed
    if y.ndim == 2:
        y_res = np.array([librosa.resample(y[ch], orig_sr=sr, target_sr=target_sr)
                          for ch in range(y.shape[0])])
    else:
        y_res = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    elapsed = time.perf_counter() - t0
    info = {
        "Original SR":   f"{sr} Hz",
        "Target SR":     f"{target_sr} Hz",
        "Old Samples":   str(y.shape[-1]),
        "New Samples":   str(y_res.shape[-1]),
        "Processing Time": f"{elapsed*1000:.2f} ms",
    }
    print(f"[RESAMPLE] {sr} -> {target_sr} Hz, time={elapsed*1000:.2f}ms")
    return y_res, target_sr, info, elapsed

def step_to_mono(y):
    t0 = time.perf_counter()
    if y.ndim == 2:
        y_mono = np.mean(y, axis=0)
        elapsed = time.perf_counter() - t0
        info = {
            "Input Channels":  str(y.shape[0]),
            "Output Channels": "1 (Mono)",
            "Method":          "Channel averaging",
            "Samples":         str(y_mono.shape[0]),
            "Processing Time": f"{elapsed*1000:.2f} ms",
        }
        print(f"[MONO] stereo->mono, time={elapsed*1000:.2f}ms")
        return y_mono, info, elapsed
    elapsed = time.perf_counter() - t0
    info = {"Status": "Already mono, skipped", "Channels": "1",
            "Processing Time": f"{elapsed*1000:.2f} ms"}
    return y, info, elapsed

def step_noise_reduction(y, sr):
    t0 = time.perf_counter()
    D         = librosa.stft(y)
    magnitude = np.abs(D)
    phase     = np.angle(D)
    duration  = librosa.get_duration(y=y, sr=sr)
    noise_frames  = max(int(0.5 * D.shape[1] / duration), 5)
    noise_profile = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
    threshold     = noise_profile * 1.5
    mask          = magnitude > threshold
    suppressed    = int(np.sum(~mask))
    D_clean       = (magnitude * mask) * np.exp(1j * phase)
    y_clean       = librosa.istft(D_clean, length=len(y))
    elapsed = time.perf_counter() - t0
    snr_before = 10 * np.log10(np.mean(y**2)       / (np.mean(noise_profile**2) + 1e-10))
    snr_after  = 10 * np.log10(np.mean(y_clean**2) / (np.mean(noise_profile**2) + 1e-10))
    info = {
        "Method":          "Spectral gating",
        "Noise Frames":    str(noise_frames),
        "Threshold":       "1.5x noise floor",
        "Bins Suppressed": str(suppressed),
        "SNR Before":      f"{snr_before:.2f} dB",
        "SNR After":       f"{snr_after:.2f} dB",
        "Processing Time": f"{elapsed*1000:.2f} ms",
    }
    print(f"[NOISE] suppressed {suppressed} bins, time={elapsed*1000:.2f}ms")
    return y_clean, info, elapsed

def step_normalize(y):
    t0   = time.perf_counter()
    peak = np.max(np.abs(y))
    rms_before = np.sqrt(np.mean(y**2))
    if peak == 0:
        elapsed = time.perf_counter() - t0
        return y, {"Status": "Silent audio, skipped",
                   "Processing Time": f"{elapsed*1000:.2f} ms"}, elapsed
    y_norm    = y / peak
    rms_after = np.sqrt(np.mean(y_norm**2))
    elapsed   = time.perf_counter() - t0
    info = {
        "Peak Before":   f"{peak:.6f}",
        "Peak After":    "1.000000",
        "RMS Before":    f"{rms_before:.6f}",
        "RMS After":     f"{rms_after:.6f}",
        "Gain Applied":  f"{1/peak:.4f}x ({20*np.log10(1/peak):.2f} dB)",
        "Processing Time": f"{elapsed*1000:.2f} ms",
    }
    print(f"[NORM] peak {peak:.4f}->1.0, time={elapsed*1000:.2f}ms")
    return y_norm, info, elapsed

def process_audio_pipeline(audio_path):
    print("\n=== PIPELINE START ===")
    t_total = time.perf_counter()

    y, sr, i1, t1 = step_load(audio_path)
    y, sr, i2, t2 = step_resample(y, sr)
    y,     i3, t3 = step_to_mono(y)
    y,     i4, t4 = step_noise_reduction(y, sr)
    y,     i5, t5 = step_normalize(y)

    total_pipeline = time.perf_counter() - t_total

    # Capture intermediate audio arrays for display
    def to_mono(a): return np.mean(a, axis=0) if a.ndim == 2 else a
    raw_y, raw_sr = librosa.load(audio_path, sr=None, mono=False)
    stages = [
        ("1. Loaded (Raw)",    to_mono(raw_y), raw_sr, i1),
        ("2. Resampled",       y,              sr,     i2),
        ("3. Mono Conversion", y,              sr,     i3),
        ("4. Noise Reduction", y,              sr,     i4),
        ("5. Normalized",      y,              sr,     i5),
    ]

    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    processed_bytes = buf.getvalue()

    processed_path = os.path.join(UPLOAD_DIR, "processed_audio.wav")
    sf.write(processed_path, y, sr, format="WAV", subtype="PCM_16")

    timing = {
        "t_load":     t1, "t_resample": t2, "t_mono": t3,
        "t_noise":    t4, "t_norm":     t5, "t_total": total_pipeline,
    }
    print(f"=== PIPELINE DONE === total={total_pipeline*1000:.2f}ms | {len(processed_bytes)} bytes")
    return processed_bytes, processed_path, stages, timing

###############################################################################
# ================= PREPROCESSING DISPLAY WINDOW =================
###############################################################################

def show_preprocessing_window(stages, timing):
    win = Toplevel()
    win.title("Audio Pre-Processing — Step-by-Step Output")
    win.geometry("980x720")
    win.configure(bg="#121212")

    Label(win, text="Audio Pre-Processing Output",
          font=("Arial", 15, "bold"), fg="white", bg="#121212").pack(pady=(12, 2))
    Label(win, text="Each tab shows the waveform, mel-spectrogram and stats after that processing step.",
          font=("Arial", 9), fg="#aaaaaa", bg="#121212").pack(pady=(0, 4))

    # --- Total pipeline time bar ---
    t_keys   = ["t_load", "t_resample", "t_mono", "t_noise", "t_norm"]
    t_labels = ["Load", "Resample", "Mono", "Noise Reduction", "Normalize"]
    t_vals   = [timing[k] * 1000 for k in t_keys]   # ms
    t_total  = timing["t_total"] * 1000

    summary_frame = Frame(win, bg="#1e1e1e", bd=1, relief=SOLID)
    summary_frame.pack(padx=15, pady=(2, 6), fill=X)
    Label(summary_frame, text=f"  Total Pipeline Time: {t_total:.2f} ms",
          font=("Arial", 10, "bold"), fg="#4CAF50", bg="#1e1e1e").pack(side=LEFT, padx=6, pady=4)
    for lbl, ms in zip(t_labels, t_vals):
        Label(summary_frame, text=f"  {lbl}: {ms:.1f}ms",
              font=("Arial", 8), fg="#ffeb3b", bg="#1e1e1e").pack(side=LEFT, padx=4, pady=4)

    # --- Tabs ---
    style = ttk.Style()
    style.theme_use("default")
    style.configure("TNotebook",     background="#1e1e1e", borderwidth=0)
    style.configure("TNotebook.Tab", background="#2a2a2a", foreground="white",
                                     padding=[10, 5], font=("Arial", 9, "bold"))
    style.map("TNotebook.Tab",       background=[("selected", "#4CAF50")],
                                     foreground=[("selected", "white")])
    style.configure("TFrame",        background="#121212")

    notebook = ttk.Notebook(win)
    notebook.pack(fill=BOTH, expand=True, padx=10, pady=2)

    tab_colors = ["#00e5ff", "#69ff47", "#ff9100", "#ff4081", "#e040fb"]

    for i, (label, y, sr, info) in enumerate(stages):
        color = tab_colors[i % len(tab_colors)]

        # Per-step figure
        fig, (ax_w, ax_s) = plt.subplots(1, 2, figsize=(11, 3.0), facecolor="#1a1a2e")
        fig.suptitle(label, color="white", fontsize=11, fontweight="bold")

        ax_w.set_facecolor("#1a1a2e")
        times = np.linspace(0, len(y)/sr, num=len(y))
        ax_w.plot(times, y, color=color, linewidth=0.7, alpha=0.9)
        ax_w.set_title("Waveform", color="white", fontsize=9)
        ax_w.set_xlabel("Time (s)", color="#aaa", fontsize=8)
        ax_w.set_ylabel("Amplitude", color="#aaa", fontsize=8)
        ax_w.tick_params(colors="#aaa", labelsize=7)
        ax_w.set_xlim([0, times[-1]])
        for sp in ax_w.spines.values(): sp.set_edgecolor("#333")
        peak = np.max(np.abs(y)); rms = np.sqrt(np.mean(y**2))
        ax_w.annotate(f"Peak={peak:.4f}  RMS={rms:.4f}",
                      xy=(0.02, 0.92), xycoords="axes fraction", fontsize=7, color="#ffeb3b",
                      bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="#555", alpha=0.8))

        ax_s.set_facecolor("#1a1a2e")
        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        img_sp = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel",
                                          fmax=8000, ax=ax_s, cmap="magma")
        fig.colorbar(img_sp, ax=ax_s, format="%+2.0f dB", pad=0.02)
        ax_s.set_title("Mel-Spectrogram", color="white", fontsize=9)
        ax_s.tick_params(colors="#aaa", labelsize=7)
        ax_s.xaxis.label.set_color("#aaa"); ax_s.yaxis.label.set_color("#aaa")
        for sp in ax_s.spines.values(): sp.set_edgecolor("#333")

        plt.tight_layout()
        step_img = os.path.join(UPLOAD_DIR, f"step_{i+1}.png")
        plt.savefig(step_img, dpi=90, bbox_inches="tight", facecolor="#1a1a2e")
        plt.close(fig)

        tab   = ttk.Frame(notebook)
        notebook.add(tab, text=f"  Step {i+1}  ")
        inner = Frame(tab, bg="#121212")
        inner.pack(fill=BOTH, expand=True)

        Label(inner, text=label, font=("Arial", 12, "bold"),
              fg=color, bg="#121212").pack(pady=(8, 2))

        pil_img = PILImage.open(step_img)
        pil_img.thumbnail((930, 290), PILImage.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img)
        lbl   = Label(inner, image=photo, bg="#121212")
        lbl.image = photo
        lbl.pack(pady=2)

        info_frame = Frame(inner, bg="#1e1e1e", bd=1, relief=SOLID)
        info_frame.pack(padx=20, pady=4, fill=X)
        Label(info_frame, text="Step Details", font=("Arial", 9, "bold"),
              fg="white", bg="#1e1e1e").grid(row=0, column=0, columnspan=4,
              pady=(6,4), padx=10, sticky=W)

        items = list(info.items())
        mid   = (len(items) + 1) // 2
        for col_off, chunk in enumerate([items[:mid], items[mid:]]):
            for r_idx, (k, v) in enumerate(chunk, start=1):
                fc = "#ffeb3b" if k == "Processing Time" else color
                Label(info_frame, text=f"  {k}:", font=("Arial", 9, "bold"),
                      fg="#aaaaaa", bg="#1e1e1e", anchor=W, width=20).grid(
                      row=r_idx, column=col_off*2,   sticky=W, padx=(10,0), pady=1)
                Label(info_frame, text=v, font=("Arial", 9),
                      fg=fc,       bg="#1e1e1e", anchor=W).grid(
                      row=r_idx, column=col_off*2+1, sticky=W, padx=(2,15), pady=1)
        Label(info_frame, text="", bg="#1e1e1e").grid(row=mid+2, column=0)

    Button(win, text="Close & Continue Encryption", command=win.destroy,
           bg="#4CAF50", fg="white", font=("Arial", 11), width=28,
           relief=FLAT, cursor="hand2").pack(pady=8)

    win.wait_window()

###############################################################################
# ================= MEL-SPECTROGRAM =================
###############################################################################

def generate_mel_spectrogram(audio_path, title="Mel-Spectrogram", save_name="mel_spectrogram.png"):
    y, sr  = librosa.load(audio_path, sr=None)
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#1e1e1e")
    ax.set_facecolor("#1e1e1e")
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel",
                                   fmax=8000, ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title, color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
    for spine in ax.spines.values(): spine.set_edgecolor("#444")
    plt.tight_layout()
    spec_path = os.path.join(UPLOAD_DIR, save_name)
    plt.savefig(spec_path, dpi=100, bbox_inches="tight", facecolor="#1e1e1e")
    plt.close(fig)
    return spec_path

def show_spectrogram_window(spec_path, title="Mel-Spectrogram"):
    win   = Toplevel()
    win.title(title)
    win.configure(bg="#1e1e1e")
    img   = PILImage.open(spec_path)
    photo = ImageTk.PhotoImage(img)
    Label(win, image=photo, bg="#1e1e1e").pack(padx=10, pady=10)
    Button(win, text="Close", command=win.destroy,
           bg="#555", fg="white", font=("Arial", 11), width=10).pack(pady=(0, 10))
    win.photo_ref = photo
    win.wait_window()

###############################################################################
# ================= RC6 =================
###############################################################################
def _rol(x, y):
    y &= 31; return ((x << y) | (x >> (32 - y))) & 0xFFFFFFFF

def _ror(x, y):
    y &= 31; return ((x >> y) | (x << (32 - y))) & 0xFFFFFFFF

def _rc6_key_schedule(key: bytes):
    P, Q = 0xB7E15163, 0x9E3779B9
    if len(key) % 4 != 0: key += b"\x00" * (4 - len(key) % 4)
    L = [int.from_bytes(key[i:i+4], "big") for i in range(0, len(key), 4)]
    S = [(P + i * Q) & 0xFFFFFFFF for i in range(44)]
    A = B = i = j = 0
    for _ in range(3 * max(len(S), len(L))):
        A = S[i] = _rol((S[i] + A + B) & 0xFFFFFFFF, 3)
        B = L[j] = _rol((L[j] + A + B) & 0xFFFFFFFF, (A + B) & 0x1F)
        i = (i + 1) % len(S); j = (j + 1) % len(L)
    return S

def rc6_encrypt(key: bytes, data: bytes):
    S   = _rc6_key_schedule(key)
    pad = 8 - (len(data) % 8)
    data += bytes([pad]) * pad
    out = []
    for i in range(0, len(data), 8):
        A = int.from_bytes(data[i:i+4], "big")
        B = int.from_bytes(data[i+4:i+8], "big")
        A = (A + S[0]) & 0xFFFFFFFF; B = (B + S[1]) & 0xFFFFFFFF
        for j in range(1, 21):
            A = (_rol(A ^ B, B) + S[2*j])   & 0xFFFFFFFF
            B = (_rol(B ^ A, A) + S[2*j+1]) & 0xFFFFFFFF
        A = (A + S[42]) & 0xFFFFFFFF; B = (B + S[43]) & 0xFFFFFFFF
        out.append(A.to_bytes(4,"big") + B.to_bytes(4,"big"))
    return b''.join(out)

def rc6_decrypt(key: bytes, data: bytes):
    S   = _rc6_key_schedule(key)
    out = []
    for i in range(0, len(data), 8):
        A = int.from_bytes(data[i:i+4], "big")
        B = int.from_bytes(data[i+4:i+8], "big")
        A = (A - S[42]) & 0xFFFFFFFF; B = (B - S[43]) & 0xFFFFFFFF
        for j in range(20, 0, -1):
            B = _ror((B - S[2*j+1]) & 0xFFFFFFFF, A) ^ A
            A = _ror((A - S[2*j])   & 0xFFFFFFFF, B) ^ B
        A = (A - S[0]) & 0xFFFFFFFF; B = (B - S[1]) & 0xFFFFFFFF
        out.append(A.to_bytes(4,"big") + B.to_bytes(4,"big"))
    result = b''.join(out)
    return result[:-result[-1]]

###############################################################################
# ================= STEGO =================
###############################################################################
def spiral_indices(h, w):
    top, left, bottom, right = 0, 0, h-1, w-1
    order = []
    while top <= bottom and left <= right:
        for c in range(left, right+1):           order.append((top, c))
        for r in range(top+1, bottom+1):         order.append((r, right))
        if top < bottom:
            for c in range(right-1, left-1, -1): order.append((bottom, c))
        if left < right:
            for r in range(bottom-1, top, -1):   order.append((r, left))
        top+=1; left+=1; bottom-=1; right-=1
    return order

def embed_payload(cover, payload):
    header = b"STEG" + struct.pack(">I", len(payload))
    data   = header + payload
    bits   = [(b >> (7-k)) & 1 for b in data for k in range(8)]
    out    = cover.copy()
    coords = spiral_indices(*cover.shape[:2])
    bit_i  = 0
    for (r, c) in coords:
        for ch in range(3):
            if bit_i >= len(bits): return out
            out[r, c, ch] = (out[r, c, ch] & 0xFE) | bits[bit_i]
            bit_i += 1
    return out

def extract_payload(stego):
    coords    = spiral_indices(*stego.shape[:2])
    bits      = [stego[r, c, ch] & 1 for (r, c) in coords for ch in range(3)]
    bytes_out = bytearray()
    payload_size = None
    for i in range(0, len(bits), 8):
        byte = 0
        for b in bits[i:i+8]: byte = (byte << 1) | b
        bytes_out.append(byte)
        if len(bytes_out) == 8:
            if bytes_out[:4] != b"STEG":
                raise ValueError("Invalid stego file — STEG header not found.")
            payload_size = struct.unpack(">I", bytes_out[4:8])[0]
            total_needed = 8 + payload_size
        if payload_size and len(bytes_out) >= total_needed: break
    return bytes(bytes_out[8:8+payload_size])

###############################################################################
# ================= TIMING DISPLAY WINDOW =================
###############################################################################

def show_timing_window(title, rows, highlight_total=True):
    """
    Generic timing popup window.
    rows = list of (label, value, is_total) tuples
    """
    win = Toplevel()
    win.title(title)
    win.configure(bg="#121212")
    win.resizable(False, False)

    Label(win, text=title, font=("Arial", 13, "bold"),
          fg="white", bg="#121212").pack(pady=(14, 6), padx=20)

    frame = Frame(win, bg="#1e1e1e", bd=1, relief=SOLID)
    frame.pack(padx=20, pady=6, fill=X)

    for i, (lbl, val, is_total) in enumerate(rows):
        bg_row = "#2a2a2a" if i % 2 == 0 else "#1e1e1e"
        row    = Frame(frame, bg=bg_row)
        row.pack(fill=X)
        fg_lbl = "#4CAF50" if is_total else "#aaaaaa"
        fg_val = "#4CAF50" if is_total else "#ffeb3b"
        font_w = "bold" if is_total else "normal"
        Label(row, text=f"  {lbl}", font=("Arial", 10, font_w),
              fg=fg_lbl, bg=bg_row, width=32, anchor=W).pack(side=LEFT, pady=5, padx=(6,0))
        Label(row, text=val, font=("Arial", 10, font_w),
              fg=fg_val, bg=bg_row, anchor=W).pack(side=LEFT, pady=5, padx=(4,10))

    Button(win, text="Close", command=win.destroy,
           bg="#555", fg="white", font=("Arial", 10), width=12,
           relief=FLAT, cursor="hand2").pack(pady=10)

    win.wait_window()

###############################################################################
# ================= ENCRYPT =================
###############################################################################
def encrypt_audio():
    audio = filedialog.askopenfilename(title="Select Audio File")
    if not audio: return
    cover = filedialog.askopenfilename(title="Select Cover Image")
    if not cover: return

    # --- Run preprocessing pipeline ---
    t_enc_start = time.perf_counter()
    processed_bytes, processed_path, stages, timing = process_audio_pipeline(audio)

    # --- Show step-by-step preprocessing window ---
    show_preprocessing_window(stages, timing)

    # --- KEM key setup ---
    pub_path = os.path.join(UPLOAD_DIR, "pubkey.bin")
    t_kem = time.perf_counter()
    if not os.path.exists(pub_path):
        pk, sk = kem.generate_keypair()
        open(pub_path, "wb").write(pk)
        open(os.path.join(UPLOAD_DIR, "privkey.bin"), "wb").write(sk)
        print("[KEM] New keypair generated.")
    else:
        print("[KEM] Existing keypair loaded.")

    pubkey             = open(pub_path, "rb").read()
    kem_cipher, shared = kem.encrypt(pubkey)
    rc6_key            = shared[:16]
    t_kem = time.perf_counter() - t_kem

    # --- RC6 Encrypt ---
    t_rc6 = time.perf_counter()
    enc_data = rc6_encrypt(rc6_key, processed_bytes)
    t_rc6    = time.perf_counter() - t_rc6
    payload  = kem_cipher + enc_data

    print(f"[ENCRYPT] KEM cipher   : {len(kem_cipher)} bytes  ({t_kem*1000:.2f}ms)")
    print(f"[ENCRYPT] RC6 encrypt  : {len(enc_data)} bytes  ({t_rc6*1000:.2f}ms)")

    # --- Capacity check ---
    cover_img = cv2.imread(cover)
    if cover_img is None:
        messagebox.showerror("Error", "Could not read cover image."); return

    h, w           = cover_img.shape[:2]
    capacity_bytes = (h * w * 3) // 8
    required_bytes = 8 + len(payload)
    print(f"[STEGO] {w}x{h} | cap={capacity_bytes} | req={required_bytes}")

    if required_bytes > capacity_bytes:
        messagebox.showerror("Image Too Small",
            f"Cover image cannot hold the encrypted audio!\n\n"
            f"Image capacity : {capacity_bytes:,} bytes\n"
            f"Required       : {required_bytes:,} bytes\n\n"
            f"Use a larger image (e.g. 1920x1080 PNG)."); return

    # --- Embed stego ---
    t_stego = time.perf_counter()
    stego   = embed_payload(cover_img, payload)
    stego_path = os.path.join(UPLOAD_DIR, "stego.png")
    cv2.imwrite(stego_path, stego)
    t_stego = time.perf_counter() - t_stego

    # --- Verify ---
    t_verify   = time.perf_counter()
    verify_img = cv2.imread(stego_path)
    try:
        extracted = extract_payload(verify_img)
        verify_ok = (extracted == payload)
    except Exception as e:
        verify_ok = False
        print(f"[VERIFY] Exception: {e}")
    t_verify = time.perf_counter() - t_verify

    t_total_enc = time.perf_counter() - t_enc_start
    print(f"[VERIFY] {'PASSED' if verify_ok else 'FAILED'}")
    print(f"[ENCRYPT TOTAL] {t_total_enc*1000:.2f}ms")

    messagebox.showinfo("Encryption Successful",
        f"Audio processed and encrypted!\n\n"
        f"Payload size    : {len(payload):,} bytes\n"
        f"Image capacity  : {capacity_bytes:,} bytes\n"
        f"Stego verify    : {'PASSED' if verify_ok else 'FAILED'}\n\n"
        f"Stego image saved to:\n{stego_path}")

    # --- Show timing window ---
    rows = [
        ("Pipeline: Load Audio",            f"{timing['t_load']*1000:.2f} ms",    False),
        ("Pipeline: Resample",              f"{timing['t_resample']*1000:.2f} ms", False),
        ("Pipeline: Mono Conversion",       f"{timing['t_mono']*1000:.2f} ms",    False),
        ("Pipeline: Noise Reduction",       f"{timing['t_noise']*1000:.2f} ms",   False),
        ("Pipeline: Normalization",         f"{timing['t_norm']*1000:.2f} ms",    False),
        ("Total Pipeline Time",             f"{timing['t_total']*1000:.2f} ms",   True),
        ("KEM Key Encapsulation",           f"{t_kem*1000:.2f} ms",               False),
        ("RC6 Encryption",                  f"{t_rc6*1000:.2f} ms",               False),
        ("Steganography Embed",             f"{t_stego*1000:.2f} ms",             False),
        ("Stego Verification",              f"{t_verify*1000:.2f} ms",            False),
        ("Total Encryption Time",           f"{t_total_enc*1000:.2f} ms",         True),
    ]
    show_timing_window("Encryption — Processing Time Report", rows)

###############################################################################
# ================= DECRYPT =================
###############################################################################
def decrypt_audio():
    stego_path = filedialog.askopenfilename(title="Select Stego Image")
    if not stego_path: return

    priv_path = os.path.join(UPLOAD_DIR, "privkey.bin")
    if not os.path.exists(priv_path):
        messagebox.showerror("Error", "Private key not found!\nPlease run encryption first.")
        return

    t_dec_start = time.perf_counter()

    priv      = open(priv_path, "rb").read()
    stego_img = cv2.imread(stego_path)
    if stego_img is None:
        messagebox.showerror("Error", "Could not read the selected stego image."); return

    print(f"[DECRYPT] Stego: {stego_img.shape[1]}x{stego_img.shape[0]}")

    # --- Extract payload ---
    t_extract = time.perf_counter()
    try:
        payload = extract_payload(stego_img)
    except Exception as e:
        messagebox.showerror("Extraction Failed",
            f"Could not extract payload:\n{e}\n\nMake sure you selected the correct stego.png."); return
    t_extract = time.perf_counter() - t_extract
    print(f"[DECRYPT] Extracted {len(payload)} bytes  ({t_extract*1000:.2f}ms)")

    if len(payload) < kem.CIPHERTEXT_SIZE:
        messagebox.showerror("Error",
            f"Payload too small ({len(payload)} bytes).\n"
            f"Expected >= {kem.CIPHERTEXT_SIZE} bytes."); return

    kem_cipher = payload[:kem.CIPHERTEXT_SIZE]
    enc_data   = payload[kem.CIPHERTEXT_SIZE:]

    # --- KEM Decapsulation ---
    t_kem = time.perf_counter()
    try:
        shared  = kem.decrypt(priv, kem_cipher)
        rc6_key = shared[:16]
    except Exception as e:
        messagebox.showerror("KEM Failed", f"Key decapsulation failed:\n{e}"); return
    t_kem = time.perf_counter() - t_kem
    print(f"[DECRYPT] KEM decap  ({t_kem*1000:.2f}ms)")

    # --- RC6 Decrypt ---
    t_rc6 = time.perf_counter()
    try:
        decrypted = rc6_decrypt(rc6_key, enc_data)
    except Exception as e:
        messagebox.showerror("Decryption Failed", f"RC6 decryption error:\n{e}"); return
    t_rc6 = time.perf_counter() - t_rc6
    print(f"[DECRYPT] RC6 decrypt {len(decrypted)} bytes  ({t_rc6*1000:.2f}ms)")

    # --- Save recovered WAV ---
    t_save = time.perf_counter()
    recovered_path = os.path.join(UPLOAD_DIR, "recovered.wav")
    open(recovered_path, "wb").write(decrypted)
    t_save = time.perf_counter() - t_save

    t_total_dec = time.perf_counter() - t_dec_start
    print(f"[DECRYPT TOTAL] {t_total_dec*1000:.2f}ms")

    # --- Mel-spectrogram ---
    try:
        spec_path = generate_mel_spectrogram(
            recovered_path,
            title="Recovered Audio - Mel-Spectrogram",
            save_name="recovered_spectrogram.png"
        )
        messagebox.showinfo("Decryption Successful",
            f"Audio recovered successfully!\n\n"
            f"Payload extracted : {len(payload):,} bytes\n"
            f"Decrypted audio   : {len(decrypted):,} bytes\n\n"
            f"Saved to:\n{recovered_path}\n\nShowing mel-spectrogram.")
        show_spectrogram_window(spec_path, title="Recovered Audio - Mel-Spectrogram")
    except Exception as e:
        messagebox.showinfo("Decryption Successful",
            f"Audio saved to:\n{recovered_path}\n\n(Spectrogram error: {e})")

    # --- Show timing window ---
    rows = [
        ("Stego Payload Extraction",    f"{t_extract*1000:.2f} ms",    False),
        ("KEM Key Decapsulation",       f"{t_kem*1000:.2f} ms",        False),
        ("RC6 Decryption",              f"{t_rc6*1000:.2f} ms",        False),
        ("Save Recovered WAV",          f"{t_save*1000:.2f} ms",       False),
        ("Total Decryption Time",       f"{t_total_dec*1000:.2f} ms",  True),
    ]
    show_timing_window("Decryption — Processing Time Report", rows)

###############################################################################
# ================= GUI =================
###############################################################################
def start_gui():
    root = Tk()
    root.title("POST-QUANTUM AUDIO STEGO SYSTEM")
    root.geometry("640x500")
    root.configure(bg="#1e1e1e")

    Label(root, text="Secure Audio Steganography",
          font=("Arial", 20, "bold"), fg="white", bg="#1e1e1e").pack(pady=20)
    Label(root,
          text="Pipeline: Load  ->  Resample (22050 Hz)  ->  Mono  ->  Noise Reduction  ->  Normalize",
          font=("Arial", 9), fg="#aaaaaa", bg="#1e1e1e").pack(pady=(0, 15))

    Button(root, text="Encrypt Audio", font=("Arial", 16), width=22,
           command=encrypt_audio, bg="#4CAF50", fg="white").pack(pady=10)
    Button(root, text="Decrypt Audio", font=("Arial", 16), width=22,
           command=decrypt_audio, bg="#2196F3", fg="white").pack(pady=10)

    frame = Frame(root, bg="#2a2a2a", bd=1, relief=SOLID)
    frame.pack(pady=15, padx=30, fill=X)
    Label(frame, text="Audio Processing Steps", font=("Arial", 10, "bold"),
          fg="#ffffff", bg="#2a2a2a").pack(pady=(8, 4))

    steps = [
        ("1. Pre-processing",  "Load audio, detect channels & sample rate"),
        ("2. Resampling",      "Convert to 22050 Hz standard rate"),
        ("3. Mono Conversion", "Stereo -> Mono (channel averaging)"),
        ("4. Noise Reduction", "Spectral gating on estimated noise floor"),
        ("5. Normalization",   "Peak normalization to [-1.0, 1.0]"),
    ]
    for name, desc in steps:
        row = Frame(frame, bg="#2a2a2a")
        row.pack(anchor=W, padx=12, pady=2)
        Label(row, text=f"  {name}:", font=("Arial", 9, "bold"),
              fg="#4CAF50", bg="#2a2a2a", width=22, anchor=W).pack(side=LEFT)
        Label(row, text=desc, font=("Arial", 9),
              fg="#cccccc", bg="#2a2a2a").pack(side=LEFT)

    Label(frame, text="", bg="#2a2a2a").pack(pady=2)
    root.mainloop()

if __name__ == "__main__":
    start_gui()