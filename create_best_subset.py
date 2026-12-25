import os
import shutil

# Original dataset
SOURCE_FOLDER = "dataset/lfw/lfw-deepfunneled/lfw-deepfunneled"

# New subset
DESTINATION_FOLDER = "dataset/lfw_subset"

TOP_PEOPLE = 100

# Remove old subset if it exists
if os.path.exists(DESTINATION_FOLDER):
    shutil.rmtree(DESTINATION_FOLDER)

os.makedirs(DESTINATION_FOLDER)

# Count images per person
people = []

for person in os.listdir(SOURCE_FOLDER):
    person_path = os.path.join(SOURCE_FOLDER, person)

    if os.path.isdir(person_path):
        image_count = len([
            f for f in os.listdir(person_path)
            if f.endswith(".jpg")
        ])

        people.append((person, image_count))

# Sort by image count (highest first)
people.sort(key=lambda x: x[1], reverse=True)

# Select top people
selected_people = people[:TOP_PEOPLE]

print("Top 100 people selected:\n")

for person, count in selected_people:
    print(f"{person} -> {count} images")

print("\nCreating subset...\n")

for person, count in selected_people:

    src = os.path.join(SOURCE_FOLDER, person)
    dst = os.path.join(DESTINATION_FOLDER, person)

    shutil.copytree(src, dst)

print("LFW Subset Created Successfully!")
print(f"Saved at: {DESTINATION_FOLDER}")