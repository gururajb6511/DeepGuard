import os

real_path = "dataset/real"
fake_path = "dataset/fake"

real_images = os.listdir(real_path)
fake_images = os.listdir(fake_path)

print("Real images:", len(real_images))
print("Fake images:", len(fake_images))