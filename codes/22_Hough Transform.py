import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image
img = cv2.imread("10261.jpg")

# Convert image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect edges using Canny
edges = cv2.Canny(gray, 50, 150)

# Apply Hough Transform
lines = cv2.HoughLinesP(
    edges,
    1,
    np.pi / 180,
    100,
    minLineLength=50,
    maxLineGap=10
)

# Draw detected lines
result = img.copy()

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)[:4]
        cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Display results
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(edges, cmap="gray")
plt.title("Edge Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Hough Line Detection")
plt.axis("off")

plt.tight_layout()
plt.show()