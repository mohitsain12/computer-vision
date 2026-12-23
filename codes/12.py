
import cv2
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("10261.jpg", 0)

# Global Histogram Equalization
global_eq = cv2.equalizeHist(img)

# Local Histogram Equalization using CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

local_eq = clahe.apply(img)

# Display images
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(global_eq, cmap='gray')
plt.title("Global Equalization")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(local_eq, cmap='gray')
plt.title("Local Equalization (CLAHE)")
plt.axis("off")

# Histograms
plt.subplot(2, 3, 4)
plt.hist(img.ravel(), 256, [0, 256])
plt.title("Original Histogram")

plt.subplot(2, 3, 5)
plt.hist(global_eq.ravel(), 256, [0, 256])
plt.title("Global Equalized Histogram")

plt.subplot(2, 3, 6)
plt.hist(local_eq.ravel(), 256, [0, 256])
plt.title("Local Equalized Histogram")

plt.tight_layout()
plt.show()
