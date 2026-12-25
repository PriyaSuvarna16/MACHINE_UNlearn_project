import os

folder = "dataset/lfw_subset"

people = os.listdir(folder)

print("Total People:", len(people))

images = 0

for person in people:
    images += len(os.listdir(os.path.join(folder, person)))

print("Total Images:", images)