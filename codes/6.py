
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read image in grayscale
img = cv2.imread("10261.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")

else:
    # Step 2: Convert image into binary image
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # Step 3: Connected Component Labelling using 4-connectivity
    count4, labels4 = cv2.connectedComponents(binary, connectivity=4)

    # Step 4: Connected Component Labelling using 8-connectivity
    count8, labels8 = cv2.connectedComponents(binary, connectivity=8)

    # Step 5: Remove background from object count
    objects4 = count4 - 1
    objects8 = count8 - 1

    # Step 6: Display results
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Grayscale Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(binary, cmap="gray")
    plt.title("Binary Image")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(labels4, cmap="nipy_spectral")
    plt.title("4-Connected Components")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(labels8, cmap="nipy_spectral")
    plt.title("8-Connected Components")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Step 7: Print number of objects
    print("Number of objects using 4-connectivity:", objects4)
    print("Number of objects using 8-connectivity:", objects8)
