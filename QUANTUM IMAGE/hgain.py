import os
import cv2
import struct
import numpy as np
from scipy.fftpack import dct, idct
from pqcrypto.kem import mceliece348864 as kem
from skimage.metrics import structural_similarity as ssim
from tkinter import *
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk

UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

###############################################################################
# Utility: DCT "compression"
###############################################################################
def dct_idct_color(img_bgr):
    size = min(img_bgr.shape[0], img_bgr.shape[1])
    img_bgr = cv2.resize(img_bgr, (size, size))
    out = np.zeros_like(img_bgr, dtype=np.float32)
    for c in range(3):
        chan = img_bgr[:, :, c].astype(np.float32)
        d = dct(dct(chan, axis=0, norm="ortho"), axis=1, norm="ortho")
        rec = idct(idct(d, axis=0, norm="ortho"), axis=1, norm="ortho")
        out[:, :, c] = rec
    return np.clip(out, 0, 255).astype(np.uint8)

###############################################################################
# RC6 (64-bit block variant)
###############################################################################
def _rol(x, y):
    y &= 31
    return ((x << y) | (x >> (32 - y))) & 0xFFFFFFFF

def _rc6_key_schedule(key: bytes):
    w, r = 32, 20
    P, Q = 0xB7E15163, 0x9E3779B9
    if len(key) % 4 != 0:
        key = key + b"\x00" * (4 - (len(key) % 4))
    L = [int.from_bytes(key[i:i+4], "big") for i in range(0, len(key), 4)]
    S = [(P + i * Q) & 0xFFFFFFFF for i in range(2 * r + 4)]
    A = B = i = j = 0
    v = 3 * max(len(S), len(L))
    for _ in range(v):
        A = S[i] = _rol((S[i] + A + B) & 0xFFFFFFFF, 3)
        B = L[j] = _rol((L[j] + A + B) & 0xFFFFFFFF, (A + B) & 0x1F)
        i = (i + 1) % len(S)
        j = (j + 1) % len(L)
    return S

def _rc6_encrypt_block8(block8: bytes, S, r=20) -> bytes:
    A = int.from_bytes(block8[:4], "big")
    B = int.from_bytes(block8[4:], "big")
    A = (A + S[0]) & 0xFFFFFFFF
    B = (B + S[1]) & 0xFFFFFFFF
    for i in range(1, r + 1):
        A = (_rol(A ^ B, B) + S[2 * i]) & 0xFFFFFFFF
        B = (_rol(B ^ A, A) + S[2 * i + 1]) & 0xFFFFFFFF
    A = (A + S[2 * r + 2]) & 0xFFFFFFFF
    B = (B + S[2 * r + 3]) & 0xFFFFFFFF
    return A.to_bytes(4, "big") + B.to_bytes(4, "big")

def _pkcs7_pad(data: bytes, block=8) -> bytes:
    pad = block - (len(data) % block)
    return data + bytes([pad]) * pad

def rc6_encrypt(key: bytes, data: bytes) -> bytes:
    S = _rc6_key_schedule(key)
    data = _pkcs7_pad(data, 8)
    out = []
    for i in range(0, len(data), 8):
        out.append(_rc6_encrypt_block8(data[i:i+8], S))
    return b"".join(out)

###############################################################################
# Stego (spiral order)
###############################################################################
def spiral_indices(h, w):
    top, left = 0, 0
    bottom, right = h - 1, w - 1
    order = []
    while top <= bottom and left <= right:
        for c in range(left, right + 1):
            order.append((top, c))
        for r in range(top + 1, bottom + 1):
            order.append((r, right))
        if top < bottom:
            for c in range(right - 1, left - 1, -1):
                order.append((bottom, c))
        if left < right:
            for r in range(bottom - 1, top, -1):
                order.append((r, left))
        top += 1; left += 1; bottom -= 1; right -= 1
    return order

def embed_bytes_lsb_spiral(cover_bgr: np.ndarray, payload: bytes, lsb_count=3) -> np.ndarray:
    h, w, _ = cover_bgr.shape
    magic = b"STEG"
    header = magic + struct.pack(">I", len(payload))
    data = header + payload

    bits = []
    for b in data:
        for k in range(8):
            bits.append((b >> (7 - k)) & 1)

    capacity_bits = h * w * 3 * lsb_count
    if len(bits) > capacity_bits:
        raise ValueError("Payload too large")

    out = cover_bgr.copy()
    coords = spiral_indices(h, w)
    bit_i = 0
    clear_mask = 0xFF ^ ((1 << lsb_count) - 1)

    for (r, c) in coords:
        for ch in range(3):
            if bit_i >= len(bits):
                return out
            new_bits = 0
            take = min(lsb_count, len(bits) - bit_i)
            for _ in range(take):
                new_bits = (new_bits << 1) | bits[bit_i]
                bit_i += 1
            if take < lsb_count:
                new_bits <<= (lsb_count - take)
            val = int(out[r, c, ch])
            val = (val & clear_mask) | new_bits
            out[r, c, ch] = np.uint8(val)
    return out

###############################################################################
# Metrics
###############################################################################
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def psnr(img1, img2):
    err = mse(img1, img2)
    if err == 0: return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(err))

###############################################################################
# IMAGE PIPELINE 
###############################################################################
def run_pipeline(secret_img_path, cover_img_path):
    pub_path = os.path.join(UPLOAD_DIR, "pubkey.bin")
    if not os.path.exists(pub_path):
        pk, sk = kem.generate_keypair()
        with open(pub_path, "wb") as f: f.write(pk)
        with open(os.path.join(UPLOAD_DIR, "privkey.bin"), "wb") as f: f.write(sk)

    with open(pub_path, "rb") as f:
        pubkey = f.read()

    cover = cv2.imread(cover_img_path)
    cover_path = os.path.join(UPLOAD_DIR, "cover.png")
    cv2.imwrite(cover_path, cover)

    secret_img = cv2.imread(secret_img_path)
    secret_img = cv2.resize(secret_img, (100, 100))
    _, enc_buf = cv2.imencode(".png", secret_img)
    to_encrypt = enc_buf.tobytes()

    kem_cipher, shared_key = kem.encrypt(pubkey)
    rc6_key = shared_key[:16]
    enc_sym = rc6_encrypt(rc6_key, to_encrypt)
    payload = kem_cipher + enc_sym

    stego = embed_bytes_lsb_spiral(cover, payload, lsb_count=2)
    stego_path = os.path.join(UPLOAD_DIR, "stego.png")
    cv2.imwrite(stego_path, stego)

    return cover_path, stego_path, mse(cover, stego), psnr(cover, stego), ssim(cover, stego, channel_axis=2)

###############################################################################
# TEXT PIPELINE (ADDED)
###############################################################################
def run_text_pipeline(secret_text, cover_img_path):

    pub_path = os.path.join(UPLOAD_DIR, "pubkey.bin")
    if not os.path.exists(pub_path):
        pk, sk = kem.generate_keypair()
        with open(pub_path, "wb") as f: f.write(pk)
        with open(os.path.join(UPLOAD_DIR, "privkey.bin"), "wb") as f: f.write(sk)

    with open(pub_path, "rb") as f:
        pubkey = f.read()

    cover = cv2.imread(cover_img_path)
    cover_path = os.path.join(UPLOAD_DIR, "cover.png")
    cv2.imwrite(cover_path, cover)

    kem_cipher, shared_key = kem.encrypt(pubkey)
    rc6_key = shared_key[:16]
    enc_sym = rc6_encrypt(rc6_key, secret_text.encode("utf-8"))
    payload = kem_cipher + enc_sym

    stego = embed_bytes_lsb_spiral(cover, payload, lsb_count=2)
    stego_path = os.path.join(UPLOAD_DIR, "stego.png")
    cv2.imwrite(stego_path, stego)

    return cover_path, stego_path, mse(cover, stego), psnr(cover, stego), ssim(cover, stego, channel_axis=2)

###############################################################################
# GUI
###############################################################################
def start_gui():
    root = Tk()
    root.title("McEliece + RC6 + Spiral LSB Steganography")

    Label(root, text="Choose Mode:").pack(pady=10)

    def image_mode():

        # ---- Capture Secret Image From Webcam ----
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Webcam not detected")
            return

        messagebox.showinfo("Info", "Press 'S' to capture image")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("Capture Secret Image - Press S to Save", frame)

            key = cv2.waitKey(1)
            if key == ord('s') or key == ord('S'):
                secret_path = os.path.join(UPLOAD_DIR, "captured_secret.png")
                cv2.imwrite(secret_path, frame)
                break
            elif key == 27:  # ESC to cancel
                cap.release()
                cv2.destroyAllWindows()
                return

        cap.release()
        cv2.destroyAllWindows()

        # ---- Select Cover Image ----
        cover_path = filedialog.askopenfilename(title="Select Cover Image")
        if not cover_path:
            return

        cover_path, stego_path, mse_val, psnr_val, ssim_val = run_pipeline(secret_path, cover_path)

        messagebox.showinfo(
            "Results",
            f"MSE: {mse_val:.4f}\nPSNR: {psnr_val:.2f}\nSSIM: {ssim_val:.4f}"
        )


    def text_mode():
        secret_text = simpledialog.askstring("Input", "Enter secret text:")
        if not secret_text:
            return
        cover_path = filedialog.askopenfilename(title="Select Cover Image")
        if not cover_path:
            return
        cover_path, stego_path, mse_val, psnr_val, ssim_val = run_text_pipeline(secret_text, cover_path)
        messagebox.showinfo("Results", f"MSE: {mse_val:.4f}\nPSNR: {psnr_val:.2f}\nSSIM: {ssim_val:.4f}")

    Button(root, text="Encrypt & Hide IMAGE", command=image_mode).pack(pady=5)
    Button(root, text="Encrypt & Hide TEXT", command=text_mode).pack(pady=5)

    root.mainloop()

if __name__ == "__main__":
    start_gui()
