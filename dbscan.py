import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

df=pd.read_csv("https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv")

df["Gender"] = df["Gender"].replace({"Male":1,"Female":0})

matrix = np.array(df)
epsilon = 12
min_points = 5
points = {
    "core":[],
    "border":[],
    "noise":[]
}
clusters = []

def pca(X,dim):
    X_centered = X - X.mean(axis=0)
    cov_matrix = np.cov(X_centered.T)
    eigenvalues,eigenvectors = np.linalg.eigh(cov_matrix)
    top_eigenvectors = eigenvectors[:,eigenvectors.shape[1] - dim:eigenvectors.shape[1]]
    X_reduced = np.dot(X_centered,top_eigenvectors)

    return X_reduced

def visualizing_data(X):
    plt.scatter(X[:,0],X[:,1])
    plt.title("Mall Customer data")
    plt.show()

def core_points(points,X,epsilon):
    for i in range(X.shape[0]):
        distances = np.linalg.norm(X[i] - X,axis=1)
        distances = distances[distances <= epsilon]
        if(len(distances) >= min_points):
            points["core"].append(i)

def border_points(points,X,epsilon):
    for i in range(X.shape[0]):
        if(not(i in points["core"])):
            distances = np.linalg.norm(X[i] - X,axis=1)

            distance_mask = distances <= epsilon

            distances = distances[distance_mask]
            epsilon_neighbours = np.where(distance_mask)[0]

            included_cores = np.intersect1d(epsilon_neighbours,points["core"])

            if(len(distances) < min_points and len(included_cores) > 0):
                points["border"].append(i)

def noise_points(points,X):
    for i in range(X.shape[0]):
        if(not(i in points["core"]) and not(i in points["border"])):
            points["noise"].append(i)


# Making clusters
def make_clusters(points,X,clusters,epsilon):

    # Assigning clusters to core points
    queue = deque()
    visited = set()
    
    for point in points["core"]:

        if point in visited:
            continue

        cluster = []
        queue.append(point)

        while(queue):
            current_point = queue.popleft()
            visited.add(current_point)
            cluster.append(current_point)

            distances = np.linalg.norm(X[current_point] - X,axis=1)
            neighbours = np.where(distances <= epsilon)[0]

            for neighbour in neighbours:
                if neighbour not in visited and neighbour in points["core"]:
                    queue.append(neighbour)

        clusters.append(cluster)


    
    # Assigning clusters to border points
    for point in points["border"]:
        min_distance = float('inf')
        min_idx = 0
        for cluster in range(len(clusters)):
            distances = np.linalg.norm(X[point] - X[clusters[cluster]],axis=1)
            if(np.min(distances) < min_distance):
                min_distance = np.min(distances)
                min_idx = cluster
        clusters[min_idx].append(point)



X_reduced = pca(matrix,2)
visualizing_data(X_reduced)
core_points(points,X_reduced,epsilon)
border_points(points,X_reduced,epsilon)
noise_points(points,X_reduced)
make_clusters(points,X_reduced,clusters,epsilon)




def visualize_clusters(X, clusters, noise_points):
    plt.figure(figsize=(6,6))
    
    # Assign a color to each cluster
    colors = plt.cm.tab10(np.linspace(0, 1, len(clusters)))
    
    for idx, cluster in enumerate(clusters):
        cluster_points = X[cluster]
        plt.scatter(cluster_points[:,0], cluster_points[:,1], 
                    s=50, color=colors[idx], label=f"Cluster {idx+1}")
    
    # Plot noise points in black
    if noise_points:
        noise_data = X[noise_points]
        plt.scatter(noise_data[:,0], noise_data[:,1], 
                    s=50, color='black', marker='x', label="Noise")
    
    plt.title("Clusters after DBSCAN Implementation")
    plt.legend()
    plt.show()


# Call after clustering
visualize_clusters(X_reduced, clusters, points["noise"])