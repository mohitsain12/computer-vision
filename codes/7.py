
import math

# Define two points
P = (2, 3)
Q = (8, 7)

# Calculate differences
dx = abs(P[0] - Q[0])
dy = abs(P[1] - Q[1])

# Euclidean Distance
euclidean = math.sqrt(dx**2 + dy**2)

# City Block Distance
city_block = dx + dy

# Chessboard Distance
chessboard = max(dx, dy)

print("Euclidean Distance:", euclidean)
print("City Block Distance:", city_block)
print("Chessboard Distance:", chessboard)
