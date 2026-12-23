import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("images.jpeg", 0)

# Point detection mask
point_mask = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

point = cv2.filter2D(img, cv2.CV_32F, point_mask)
point = cv2.convertScaleAbs(point)

# Line detection masks
horizontal = np.array([
    [-1, -1, -1],
    [ 2,  2,  2],
    [-1, -1, -1]
])

vertical = np.array([
    [-1,  2, -1],
    [-1,  2, -1],
    [-1,  2, -1]
])

diagonal1 = np.array([
    [ 2, -1, -1],
    [-1,  2, -1],
    [-1, -1,  2]
])

diagonal2 = np.array([
    [-1, -1,  2],
    [-1,  2, -1],
    [ 2, -1, -1]
])

# Apply filters
h_line = cv2.filter2D(img, cv2.CV_32F, horizontal)
v_line = cv2.filter2D(img, cv2.CV_32F, vertical)
d1_line = cv2.filter2D(img, cv2.CV_32F, diagonal1)
d2_line = cv2.filter2D(img, cv2.CV_32F, diagonal2)

# Convert results for display
h_line = cv2.convertScaleAbs(h_line)
v_line = cv2.convertScaleAbs(v_line)
d1_line = cv2.convertScaleAbs(d1_line)
d2_line = cv2.convertScaleAbs(d2_line)

# Display images
plt.figure(figsize=(10, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(point, cmap="gray")
plt.title("Point Detection")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(h_line, cmap="gray")
plt.title("Horizontal Lines")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(v_line, cmap="gray")
plt.title("Vertical Lines")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(d1_line, cmap="gray")
plt.title("Diagonal Lines 1")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(d2_line, cmap="gray")
plt.title("Diagonal Lines 2")
plt.axis("off")

plt.tight_layout()
plt.show()