
import cv2
import matplotlib.pyplot as plt

# Read the image
img = cv2.imread("10261.jpg")

if img is None:
    print("Error: Image not found!")
else:
    # Increase brightness
    bright = cv2.convertScaleAbs(img, alpha=1, beta=50)

    # Increase contrast
    contrast = cv2.convertScaleAbs(img, alpha=1.5, beta=0)

    # Increase both brightness and contrast
    enhanced = cv2.convertScaleAbs(img, alpha=1.5, beta=30)

    # Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    bright_rgb = cv2.cvtColor(bright, cv2.COLOR_BGR2RGB)
    contrast_rgb = cv2.cvtColor(contrast, cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)

    # Display images
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(bright_rgb)
    plt.title("Brightness Enhanced")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(contrast_rgb)
    plt.title("Contrast Enhanced")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(enhanced_rgb)
    plt.title("Brightness + Contrast")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
