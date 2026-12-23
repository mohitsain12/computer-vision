import cv2
import matplotlib.pyplot as plt

# Step 1: Read the image
img = cv2.imread("10261.jpg")

# Step 2: Check whether image is loaded
if img is None:
    print("Error: Image not found!")
else:
    # Step 3: Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Step 4: Display image
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")
    plt.show()

    # Step 5: Display image information
    print("Image Shape:", img.shape)
    print("Image Height:", img.shape[0])
    print("Image Width:", img.shape[1])
    print("Number of Channels:", img.shape[2])