import os
import numpy as np
from keras_facenet import FaceNet
from tqdm import tqdm
from PIL import Image
import cv2

# Load FaceNet model
embedder = FaceNet()

# Folder containing cropped face images
cropped_folder = 'cropped_faces'

# Prepare lists for embeddings and filenames
embeddings = []
filenames = []

print("🔄 Generating embeddings from cropped face images...")

for file in tqdm(os.listdir(cropped_folder)):
    path = os.path.join(cropped_folder, file)

    # Only process .jpg or .png files
    if not (file.lower().endswith('.jpg') or file.lower().endswith('.png')):
        continue

    try:
        # Open image with PIL to check if it is valid
        with Image.open(path) as img:
            img = img.convert("RGB")  # Ensure 3-channel RGB
            img_np = np.array(img)    # Convert to numpy array

        # Check image shape (skip if too small or blank)
        if img_np.shape[0] < 20 or img_np.shape[1] < 20:
            print(f"⚠️ Skipped too-small image: {file}")
            continue

        # Embed using FaceNet
        embedding = embedder.embeddings([img_np])[0]
        embeddings.append(embedding)
        filenames.append(file)

    except Exception as e:
        print(f"⚠️ Error processing {file}: {e}")

# Convert to NumPy arrays
embeddings = np.array(embeddings)
filenames = np.array(filenames)

# Save to disk
np.save("face_embeddings.npy", embeddings)
np.save("face_filenames.npy", filenames)

print("✅ Saved: face_embeddings.npy and face_filenames.npy")
print(f"🧠 Total embeddings created: {len(embeddings)}")
