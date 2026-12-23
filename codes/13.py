import cv2
import matplotlib.pyplot as plt
import numpy as np

# Read image in grayscale
img = cv2.imread("images.jpeg", 0)

# Define 3x3 kernel
kernel = np.ones((3, 3), np.uint8)

# Mean Filter
mean_img = cv2.blur(img, (3, 3))

# Median Filter
median_img = cv2.medianBlur(img, 3)

# Minimum Filter
min_img = cv2.erode(img, kernel)

# Maximum Filter
max_img = cv2.dilate(img, kernel)

# Display results
plt.figure(figsize=(10, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(mean_img, cmap='gray')
plt.title("Mean Filter")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(median_img, cmap='gray')
plt.title("Median Filter")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(min_img, cmap='gray')
plt.title("Minimum Filter")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(max_img, cmap='gray')
plt.title("Maximum Filter")
plt.axis("off")

plt.tight_layout()
plt.show()