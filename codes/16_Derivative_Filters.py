import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("images.jpeg", 0)

# First-order derivative using Sobel
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

# Gradient magnitude
gradient = np.sqrt(sobel_x**2 + sobel_y**2)
gradient = cv2.convertScaleAbs(gradient)

# Second-order derivative using Laplacian
laplacian = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
laplacian_img = cv2.convertScaleAbs(laplacian)

# Display images
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(cv2.convertScaleAbs(sobel_x), cmap='gray')
plt.title("Derivative in X Direction")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cv2.convertScaleAbs(sobel_y), cmap='gray')
plt.title("Derivative in Y Direction")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(gradient, cmap='gray')
plt.title("Gradient Magnitude")
plt.axis("off")

plt.tight_layout()
plt.show()

# Display Laplacian separately
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(laplacian_img, cmap='gray')
plt.title("Laplacian Derivative")
plt.axis("off")

plt.tight_layout()
plt.show()