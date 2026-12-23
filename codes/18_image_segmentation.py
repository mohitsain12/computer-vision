import cv2
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("images.jpeg", 0)

# Simple thresholding
ret, simple = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Otsu thresholding
ret2, otsu = cv2.threshold(
    img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Adaptive thresholding
adaptive = cv2.adaptiveThreshold(
    img, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11, 2
)

# Display results
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(simple, cmap="gray")
plt.title("Simple Thresholding")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(otsu, cmap="gray")
plt.title("Otsu Thresholding")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(adaptive, cmap="gray")
plt.title("Adaptive Thresholding")
plt.axis("off")

plt.tight_layout()
plt.show()