
import cv2
import matplotlib.pyplot as plt

# Step 1: Read image in grayscale
img = cv2.imread("10261.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")

else:
    # Step 2: Get image dimensions
    rows, cols = img.shape

    # Step 3: Select center pixel
    x = rows // 2
    y = cols // 2

    # Step 4: Define 4-neighbour coordinates
    N4 = [
        (x - 1, y),  # North
        (x + 1, y),  # South
        (x, y - 1),  # West
        (x, y + 1)   # East
    ]

    # Step 5: Define diagonal neighbours
    ND = [
        (x - 1, y - 1),  # NW
        (x - 1, y + 1),  # NE
        (x + 1, y - 1),  # SW
        (x + 1, y + 1)   # SE
    ]

    # Step 6: Combine to form 8-neighbours
    N8 = N4 + ND

    # Step 7: Display center pixel value
    print("Center Pixel Coordinates:", (x, y))
    print("Center Pixel Value:", img[x, y])

    # Step 8: Display 4-neighbour values
    print("\n4-Neighbours:")
    for r, c in N4:
        if 0 <= r < rows and 0 <= c < cols:
            print((r, c), "=", img[r, c])

    # Step 9: Display diagonal neighbour values
    print("\nDiagonal Neighbours:")
    for r, c in ND:
        if 0 <= r < rows and 0 <= c < cols:
            print((r, c), "=", img[r, c])

    # Step 10: Display 8-neighbour values
    print("\n8-Neighbours:")
    for r, c in N8:
        if 0 <= r < rows and 0 <= c < cols:
            print((r, c), "=", img[r, c])

    # Step 11: Display image
    plt.imshow(img, cmap="gray")
    plt.scatter(y, x, color="red", label="Center Pixel")
    plt.title("Pixel Neighbourhood")
    plt.legend()
    plt.axis("off")
    plt.show()
