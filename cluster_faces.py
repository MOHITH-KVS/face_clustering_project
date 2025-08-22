import numpy as np
import os
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import KNeighborsClassifier
import shutil
from PIL import Image
import pickle

# ===== Load embeddings and filenames =====
embeddings = np.load('face_embeddings.npy')
filenames = np.load('face_filenames.npy')

if len(embeddings) == 0:
    print("❌ No embeddings found. Run embed_faces.py first.")
    exit()

print(f"✅ Loaded {len(embeddings)} face embeddings.")

# ===== Agglomerative Clustering =====
print("🔍 Clustering embeddings using Agglomerative Clustering...")
clustering = AgglomerativeClustering(
    n_clusters=None,
    metric='cosine',           # ✅ updated for newer scikit-learn
    linkage='average',
    distance_threshold=0.45    # adjust for stricter/looser merging
).fit(embeddings)

labels = clustering.labels_

# ===== Remove noisy/small clusters =====
print("🧹 Cleaning clusters...")
for lbl in set(labels):
    if lbl == -1:
        continue
    idx = np.where(labels == lbl)[0]
    if len(idx) < 3:
        labels[idx] = -1
    else:
        sims = cosine_similarity(embeddings[idx], embeddings[idx])
        avg_sim = (np.sum(sims) - len(idx)) / (len(idx) * (len(idx) - 1))
        if avg_sim < 0.55:  # too inconsistent
            labels[idx] = -1

# ===== Recalculate cluster count =====
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"✅ Final clusters after cleaning: {n_clusters}")

# ===== Save clustered faces to folders =====
output_dir = 'clustered_faces'
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir)

for label in set(labels):
    cluster_path = os.path.join(output_dir, f"cluster_{label}" if label != -1 else "noise")
    os.makedirs(cluster_path, exist_ok=True)

for filename, label in zip(filenames, labels):
    src_path = os.path.join("cropped_faces", filename)
    dst_path = os.path.join(output_dir, f"cluster_{label}" if label != -1 else "noise", filename)
    try:
        img = Image.open(src_path)
        img.save(dst_path)
    except Exception as e:
        print(f"⚠️ Error saving {filename}: {e}")

# ===== Save cluster mapping =====
cluster_mapping = dict(zip(filenames, labels))
with open("cluster_mapping.pkl", "wb") as f:
    pickle.dump(cluster_mapping, f)

# ===== Train k-NN classifier =====
mask = labels != -1
X_train = embeddings[mask]
y_train = labels[mask]

if len(set(y_train)) > 0:
    knn = KNeighborsClassifier(n_neighbors=3, metric='cosine')
    knn.fit(X_train, y_train)
    with open("knn_face_model.pkl", "wb") as f:
        pickle.dump(knn, f)
    print("📦 Saved k-NN model as knn_face_model.pkl")
else:
    print("⚠️ No valid clusters to train k-NN model.")

print("📁 Clustered faces saved in 'clustered_faces/' folder.")
