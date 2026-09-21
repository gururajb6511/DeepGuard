import cv2

image = cv2.imread("images/sam_image.jpg")

print("Original shape:", image.shape)

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("RGB shape:", rgb_image.shape)

# Resize image
resized = cv2.resize(rgb_image, (224, 224))

print("Resized shape:", resized.shape)

# Normalize pixel values
normalized = resized / 255.0

print("Normalized pixel:", normalized[100, 100])

# Convert back to BGR only for displaying with OpenCV
display_image = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)

cv2.imshow("Processed Image", display_image)
cv2.waitKey(0)
cv2.destroyAllWindows()