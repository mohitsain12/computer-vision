
import cv2
import matplotlib.pyplot as plt

# Step 1: Read the image
img = cv2.imread("10261.jpg")

# Check if image is loaded
if img is None:
    print("Error: Image not found!")
else:
    # Step 2: Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Step 3: Resize image to fixed dimensions
    resized = cv2.resize(img, (300, 300))

    # Step 4: Increase image size (Upscaling)
    enlarged = cv2.resize(img, (600, 600))

    # Step 5: Decrease image size (Downscaling)
    reduced = cv2.resize(img, (150, 150))

    # Convert resized images to RGB
    resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    enlarged_rgb = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
    reduced_rgb = cv2.cvtColor(reduced, cv2.COLOR_BGR2RGB)

    # Step 6: Display all images
    plt.figure(figsize=(10, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(resized_rgb)
    plt.title("Resized (300 x 300)")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(enlarged_rgb)
    plt.title("Enlarged (600 x 600)")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(reduced_rgb)
    plt.title("Reduced (150 x 150)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Step 7: Display dimensions
    print("Original Size:", img.shape)
    print("Resized Size:", resized.shape)
    print("Enlarged Size:", enlarged.shape)
    print("Reduced Size:", reduced.shape)
