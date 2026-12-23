
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read image in grayscale
img = cv2.imread("10261.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
else:
    # Step 2: Sampling - reduce spatial resolution
    h, w = img.shape

    # Reduce image dimensions to 25%
    low_res = cv2.resize(img, (w // 4, h // 4),
                         interpolation=cv2.INTER_AREA)

    # Resize back to original dimensions using nearest neighbor
    sampled_img = cv2.resize(low_res, (w, h),
                            interpolation=cv2.INTER_NEAREST)

    # Step 3: Quantization - reduce gray levels
    levels = 8
    step = 256 // levels

    quantized_img = (img // step) * step

    # Step 4: Display images
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(sampled_img, cmap="gray")
    plt.title("Sampling (Low Resolution)")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(quantized_img, cmap="gray")
    plt.title("Quantization (8 Levels)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Original Image Shape:", img.shape)
    print("Sampled Image Shape:", low_res.shape)
    print("Quantization Levels:", levels)
