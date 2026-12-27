
# WEEK 3 PROJECT
# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING

# 1. Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 2. Load the Dataset

df = pd.read_csv('Mall_Customers.csv')

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Feature Selection

X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

print("\nSelected Features:")
print(X[:5])


# 4. Feature Scaling Using StandardScaler

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nScaled Mean:")
print(X_scaled.mean(axis=0))

print("\nScaled Standard Deviation:")
print(X_scaled.std(axis=0))


# 5. Train K-Means Clustering Model

from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    n_init=10,
    random_state=42
)

clusters = kmeans.fit_predict(X_scaled)

# Add Cluster Labels to Dataset

df['Cluster'] = clusters

print("\nCustomer Count in Each Cluster:")
print(df['Cluster'].value_counts().sort_index())


# 6. Visualize Customer Segmentation

plt.figure(figsize=(10, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap='rainbow',
    s=50
)

# Display Cluster Centroids

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c='black',
    marker='X',
    label='Centroids'
)

plt.title('Customer Segmentation Using K-Means')
plt.xlabel('Annual Income (Scaled)')
plt.ylabel('Spending Score (Scaled)')
plt.legend()
plt.grid(True)

plt.show()


# 7. Model Evaluation Using Silhouette Score

from sklearn.metrics import silhouette_score

score = silhouette_score(X_scaled, clusters)

print("\nSilhouette Score:", score)


# 8. Display Final Dataset

print("\nFinal Dataset with Cluster Labels:")
print(df.head())

print("\nProject Completed Successfully!")
from sklearn.metrics import silhouette_score

score = silhouette_score(X_scaled, clusters)

print("Silhouette Score:", score)