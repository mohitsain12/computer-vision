import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("images.jpeg", 0)

# Roberts masks
roberts_x = np.array([
    [1, 0],
    [0, -1]
])

roberts_y = np.array([
    [0, 1],
    [-1, 0]
])

# Prewitt masks
prewitt_x = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
])

prewitt_y = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
])

# Sobel masks
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

# Roberts edge detection
rx = cv2.filter2D(img, cv2.CV_32F, roberts_x)
ry = cv2.filter2D(img, cv2.CV_32F, roberts_y)
roberts = cv2.magnitude(rx, ry)

# Prewitt edge detection
px = cv2.filter2D(img, cv2.CV_32F, prewitt_x)
py = cv2.filter2D(img, cv2.CV_32F, prewitt_y)
prewitt = cv2.magnitude(px, py)

# Sobel edge detection
sx = cv2.filter2D(img, cv2.CV_32F, sobel_x)
sy = cv2.filter2D(img, cv2.CV_32F, sobel_y)
sobel = cv2.magnitude(sx, sy)

# Convert to display format
roberts = cv2.convertScaleAbs(roberts)
prewitt = cv2.convertScaleAbs(prewitt)
sobel = cv2.convertScaleAbs(sobel)

# Display results
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(roberts, cmap="gray")
plt.title("Roberts Operator")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(prewitt, cmap="gray")
plt.title("Prewitt Operator")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(sobel, cmap="gray")
plt.title("Sobel Operator")
plt.axis("off")

plt.tight_layout()
plt.show()