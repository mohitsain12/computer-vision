import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("images.jpeg", 0)

# -------------------------
# SMOOTHING FILTERS
# -------------------------

# Mean Filter
mean_img = cv2.blur(img, (5, 5))

# Gaussian Filter
gaussian_img = cv2.GaussianBlur(img, (5, 5), 0)

# Median Filter
median_img = cv2.medianBlur(img, 5)

# -------------------------
# SHARPENING FILTERS
# -------------------------

# Laplacian sharpening
laplacian = cv2.Laplacian(img, cv2.CV_64F)
laplacian_img = cv2.convertScaleAbs(img - laplacian)

# Sharpening kernel
kernel = np.array([[ 0, -1,  0],
                   [-1,  5, -1],
                   [ 0, -1,  0]])

sharpen_img = cv2.filter2D(img, -1, kernel)

# -------------------------
# DISPLAY RESULTS
# -------------------------

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(mean_img, cmap='gray')
plt.title("Mean Smoothing")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(gaussian_img, cmap='gray')
plt.title("Gaussian Smoothing")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(median_img, cmap='gray')
plt.title("Median Smoothing")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(laplacian_img, cmap='gray')
plt.title("Laplacian Sharpening")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(sharpen_img, cmap='gray')
plt.title("Kernel Sharpening")
plt.axis("off")

plt.tight_layout()
plt.show()