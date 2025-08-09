import os
import hashlib
from PIL import Image
import shutil

def file_hash(filepath):
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

source_dir = 'D:/DuLieuBanDau'
target_dir = 'D:/CanhBaoNguGat'

# Dictionary to hold file hashes
hashes = {}

# Process each class folder
for class_folder in ['Buon Ngu', 'Khong Buon Ngu']:
    class_path = os.path.join(source_dir, class_folder)
    target_class_path = os.path.join(target_dir, class_folder)
    os.makedirs(target_class_path, exist_ok=True)  # Ensure target directory exists

    # Loop through files in each folder
    for filename in os.listdir(class_path):
        file_path = os.path.join(class_path, filename)
        # Get the hash of the file
        img_hash = file_hash(file_path)
        if img_hash not in hashes:
            hashes[img_hash] = filename
            # Copy file to new directory
            shutil.copy(file_path, os.path.join(target_class_path, filename))
        else:
            print(f"Duplicate found: {filename} is a duplicate of {hashes[img_hash]}")

print("Processing complete. Duplicates removed.")
