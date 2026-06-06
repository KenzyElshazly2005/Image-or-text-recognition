import cv2
import pytesseract
import os
import matplotlib.pyplot as plt

# =========================
# 1. Tesseract Path
# =========================
#pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# =========================
# 2. Folder of Images
# =========================

image_folder = "images"

# =========================
# 3. Loop through all images
# =========================

print("\n📦 Starting OCR Processing...\n")

all_text = ""

for img_name in os.listdir(image_folder):

    image_path = os.path.join(image_folder, img_name)

    img = cv2.imread(image_path)

    if img is None:
        print(f"❌ Skipping: {img_name}")
        continue

    print("\n============================")
    print("🖼️ Processing:", img_name)

    # =========================
    # Preprocessing
    # =========================

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    # =========================
    # OCR Extraction
    # =========================

    text = pytesseract.image_to_string(thresh, config="--psm 6")

    print("\n📌 Extracted Text:\n")
    print(text)

    # =========================
    # Save all results
    # =========================

    all_text += f"\n\n===== {img_name} =====\n{text}\n"

    # =========================
    # Show images (optional)
    # =========================

    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(thresh, cmap="gray")
    plt.title("Processed")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# =========================
# 4. Save Output File
# =========================

with open("output_text.txt", "w", encoding="utf-8") as f:
    f.write(all_text)

print("\n🎉 DONE! All receipts processed successfully.")
print("📁 Results saved in: output_text.txt")