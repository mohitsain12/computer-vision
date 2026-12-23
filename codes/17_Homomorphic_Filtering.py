import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read grayscale image
img = cv2.imread("images.jpeg", 0)

# Convert image to float
img = np.float32(img)

# Step 1: Log transformation
log_img = np.log1p(img)

# Step 2: Fourier Transform
fft_img = np.fft.fft2(log_img)

# Shift zero frequency to center
fft_shift = np.fft.fftshift(fft_img)

# Get image dimensions
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

# Step 3: Create Homomorphic Filter
gamma_l = 0.5
gamma_h = 2.0
c = 1
d0 = 30

# Create distance matrix
x = np.arange(rows) - crow
y = np.arange(cols) - ccol
X, Y = np.meshgrid(y, x)

D = np.sqrt(X**2 + Y**2)

# Homomorphic filter
H = (gamma_h - gamma_l) * (
    1 - np.exp(-c * (D**2 / d0**2))
) + gamma_l

# Step 4: Apply filter
filtered_fft = fft_shift * H

# Step 5: Inverse Fourier Transform
ifft_shift = np.fft.ifftshift(filtered_fft)
filtered_img = np.fft.ifft2(ifft_shift)

# Step 6: Exponential transformation
result = np.exp(np.real(filtered_img)) - 1

# Normalize result
result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
result = np.uint8(result)

# Display results
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(np.uint8(img), cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result, cmap='gray')
plt.title("Homomorphic Filtered Image")
plt.axis("off")

plt.tight_layout()
plt.show()