
import cv2
import matplotlib.pyplot as plt

# Step 1: Read the original image
img = cv2.imread("10261.jpg")

# Step 2: Check image availability
if img is None:
    print("Error: Image not found!")

else:
    # Step 3: Convert BGR image into Grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 4: Display both images
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(gray_img, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.show()

    # Step 5: Display image information
    print("Original Image Shape:", img.shape)
    print("Grayscale Image Shape:", gray_img.shape)

    # Step 6: Save grayscale image
    cv2.imwrite("grayscale_image.jpg", gray_img)
    print("Grayscale image saved successfully!")
