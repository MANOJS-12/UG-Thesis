import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from tkinter import Tk, filedialog

# ================= LOAD IMAGE =================
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError("Image not found")
    return img

# ================= ATTACKS =================
def gaussian_noise(img, mean=0, sigma=20):
    noise = np.random.normal(mean, sigma, img.shape).astype(np.int16)
    noisy = img.astype(np.int16) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def salt_pepper_noise(img, prob=0.02):
    out = img.copy()
    rnd = np.random.rand(*img.shape[:2])
    out[rnd < prob] = 0
    out[rnd > 1 - prob] = 255
    return out

def jpeg_compression(img, quality=30):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(enc, 1)

def crop_attack(img, crop_ratio=0.8):
    h, w = img.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    return img[:ch, :cw]

def rotate_attack(img, angle=15):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))

def blur_attack(img, ksize=5):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

# ================= METRICS =================
def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def psnr(img1, img2):
    err = mse(img1, img2)
    if err == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(err))

def ssim_score(img1, img2):
    return ssim(img1, img2, channel_axis=2)

# ================= DISPLAY =================
def show_images(original, attacked, title):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original Stego Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(attacked, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# ================= MAIN =================
def main():
    # ---- Tkinter file chooser ----
    Tk().withdraw()
    stego_path = filedialog.askopenfilename(
        title="Select Stego Image",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
    )

    if not stego_path:
        raise RuntimeError("No stego image selected")

    stego = load_image(stego_path)

    print("\nChoose attack:")
    print("1. Gaussian Noise")
    print("2. Salt & Pepper Noise")
    print("3. JPEG Compression")
    print("4. Cropping")
    print("5. Rotation")
    print("6. Blur")

    choice = input("Enter choice (1–6): ").strip()

    if choice == "1":
        attacked = gaussian_noise(stego)
        name = "Gaussian Noise"

    elif choice == "2":
        attacked = salt_pepper_noise(stego)
        name = "Salt & Pepper Noise"

    elif choice == "3":
        attacked = jpeg_compression(stego)
        name = "JPEG Compression"

    elif choice == "4":
        attacked = crop_attack(stego)
        name = "Cropping"

    elif choice == "5":
        attacked = rotate_attack(stego)
        name = "Rotation"

    elif choice == "6":
        attacked = blur_attack(stego)
        name = "Gaussian Blur"

    else:
        raise ValueError("Invalid choice")

    # Resize if attack changes size
    if attacked.shape != stego.shape:
        attacked = cv2.resize(attacked, (stego.shape[1], stego.shape[0]))

    # Metrics
    mse_val = mse(stego, attacked)
    psnr_val = psnr(stego, attacked)
    ssim_val = ssim_score(stego, attacked)

    print("\n===== IMAGE ANALYSIS RESULTS =====")
    print(f"Attack Type : {name}")
    print(f"MSE         : {mse_val:.4f}")
    print(f"PSNR (dB)   : {psnr_val:.2f}")
    print(f"SSIM        : {ssim_val:.4f}")

    show_images(stego, attacked, name)

if __name__ == "__main__":
    main()
