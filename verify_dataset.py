import os

folder = "dataset/lfw/lfw-deepfunneled/lfw-deepfunneled"

people = os.listdir(folder)

print("Total People:", len(people))

print("\nFirst 10 People:")

for person in people[:10]:
    print(person)