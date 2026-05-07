import os
import cv2
import struct
import numpy as np
from pqcrypto.kem import mceliece348864 as kem
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image

UPLOAD_DIR = "static/uploads"

###############################################################################
# ====================== RC6 DECRYPT ======================
###############################################################################
def _rol(x, y):
    y &= 31
    return ((x << y) | (x >> (32 - y))) & 0xFFFFFFFF

def _ror(x, y):
    y &= 31
    return ((x >> y) | (x << (32 - y))) & 0xFFFFFFFF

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

def _rc6_decrypt_block8(block8: bytes, S, r=20):
    A = int.from_bytes(block8[:4], "big")
    B = int.from_bytes(block8[4:], "big")

    A = (A - S[2 * r + 2]) & 0xFFFFFFFF
    B = (B - S[2 * r + 3]) & 0xFFFFFFFF

    for i in range(r, 0, -1):
        B = _ror((B - S[2 * i + 1]) & 0xFFFFFFFF, A) ^ A
        A = _ror((A - S[2 * i]) & 0xFFFFFFFF, B) ^ B

    A = (A - S[0]) & 0xFFFFFFFF
    B = (B - S[1]) & 0xFFFFFFFF

    return A.to_bytes(4, "big") + B.to_bytes(4, "big")

def rc6_decrypt(key: bytes, data: bytes):
    S = _rc6_key_schedule(key)
    out = []
    for i in range(0, len(data), 8):
        out.append(_rc6_decrypt_block8(data[i:i+8], S))
    decrypted = b"".join(out)

    # Remove PKCS7 padding
    pad = decrypted[-1]
    return decrypted[:-pad]

###############################################################################
# ====================== SPIRAL EXTRACTION ======================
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

def extract_payload(stego_img, lsb_count=2):
    h, w, _ = stego_img.shape
    coords = spiral_indices(h, w)

    bits = []
    for (r, c) in coords:
        for ch in range(3):
            val = stego_img[r, c, ch]
            for k in reversed(range(lsb_count)):
                bits.append((val >> k) & 1)

    # Convert bits to bytes
    bytes_out = []
    for i in range(0, len(bits), 8):
        byte = 0
        for b in bits[i:i+8]:
            byte = (byte << 1) | b
        bytes_out.append(byte)

    data = bytes(bytes_out)

    if data[:4] != b"STEG":
        raise ValueError("Invalid stego file")

    size = struct.unpack(">I", data[4:8])[0]
    payload = data[8:8+size]
    return payload

###############################################################################
# ====================== FULL DECRYPT ======================
###############################################################################
def decrypt_stego(stego_path):

    priv_path = os.path.join(UPLOAD_DIR, "privkey.bin")
    if not os.path.exists(priv_path):
        raise RuntimeError("Private key not found!")

    with open(priv_path, "rb") as f:
        privkey = f.read()

    stego = cv2.imread(stego_path)

    try:
        payload = extract_payload(stego, lsb_count=2)
    except:
        payload = extract_payload(stego, lsb_count=3)

    kem_cipher = payload[:kem.CIPHERTEXT_SIZE]
    enc_data = payload[kem.CIPHERTEXT_SIZE:]

    shared_key = kem.decrypt(privkey, kem_cipher)
    rc6_key = shared_key[:16]

    decrypted = rc6_decrypt(rc6_key, enc_data)

    # AUTO DETECT
    try:
        img_array = np.frombuffer(decrypted, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is not None:
            save_path = os.path.join(UPLOAD_DIR, "recovered_image.png")
            cv2.imwrite(save_path, img)
            return "image", save_path
    except:
        pass

    try:
        text = decrypted.decode("utf-8")
        return "text", text
    except:
        return "unknown", None

###############################################################################
# ====================== GUI ======================
###############################################################################
def start_decrypt_gui():
    root = Tk()
    root.title("Stego Decryption")

    def select_and_decrypt():
        path = filedialog.askopenfilename(title="Select Stego Image")
        if not path:
            return
        result_type, result = decrypt_stego(path)

        if result_type == "image":
            messagebox.showinfo("Success", f"Recovered Image saved at:\n{result}")
        elif result_type == "text":
            messagebox.showinfo("Recovered Text", result)
        else:
            messagebox.showerror("Error", "Decryption failed")

    Button(root, text="Select Stego Image & Decrypt", command=select_and_decrypt).pack(pady=20)
    root.mainloop()

if __name__ == "__main__":
    start_decrypt_gui()
