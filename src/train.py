# E-commerce Clustering using K-Means with PCA and t-SNE

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

os.makedirs("outputs", exist_ok=True)

# Load dataset
data_path = os.path.join("data", "ecommerce_product_clustering.csv")
df = pd.read_csv(data_path)
print(df.head())

# Keep only numeric columns
df = df.select_dtypes(include=["int64", "float64"])

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df_clustered = df.copy()
df_clustered["Cluster"] = clusters
print(df_clustered["Cluster"].value_counts())

# ---------------- PCA Visualization ----------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
plt.title("K-Means Clusters (PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.savefig(os.path.join("outputs", "pca_clusters.png"))
plt.close()

# ---------------- t-SNE Visualization ----------------
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clusters)
plt.title("K-Means Clusters (t-SNE)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.savefig(os.path.join("outputs", "tsne_clusters.png"))
plt.close()