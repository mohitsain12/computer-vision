import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("10261.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
else:
    # Find minimum and maximum intensity
    min_val = np.min(img)
    max_val = np.max(img)

    # Apply contrast stretching
    stretched = ((img - min_val) / (max_val - min_val)) * 255

    # Convert to uint8
    stretched = np.uint8(stretched)

    # Display original and stretched images
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(stretched, cmap="gray")
    plt.title("Contrast Stretched Image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Minimum intensity:", min_val)
    print("Maximum intensity:", max_val)