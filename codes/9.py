
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("10261.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
else:
    # 1. Image Negative
    negative = 255 - img

    # 2. Log Transformation
    c = 255 / np.log(1 + np.max(img))
    log_img = c * np.log(1 + img)
    log_img = np.uint8(log_img)

    # 3. Gamma Transformation
    gamma = 0.5
    gamma_img = np.uint8(255 * (img / 255.0) ** gamma)

    # 4. Thresholding
    _, threshold_img = cv2.threshold(
        img, 127, 255, cv2.THRESH_BINARY
    )

    # Display results
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(negative, cmap="gray")
    plt.title("Image Negative")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(log_img, cmap="gray")
    plt.title("Log Transformation")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(gamma_img, cmap="gray")
    plt.title("Gamma Transformation")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(threshold_img, cmap="gray")
    plt.title("Thresholding")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
