import numpy as np
from harmony_search import HarmonySearchClustering

def make_blobs(n_samples=300, centers=3, dim=2, spread=1.0, seed=None):
    rng = np.random.RandomState(seed)
    points_per = n_samples // centers
    X = []
    y = []
    for i in range(centers):
        center = rng.randn(dim) * 5.0
        pts = center + rng.randn(points_per, dim) * spread
        X.append(pts)
        y += [i] * points_per
    X = np.vstack(X)
    y = np.array(y)
    return X, y

if __name__ == '__main__':
    # exemplo simples com dados sintéticos
    X, y_true = make_blobs(n_samples=300, centers=4, dim=2, spread=0.8, seed=42)

    hs = HarmonySearchClustering(hms=15, hmcr=0.95, par=0.4, bw=0.05, max_iter=300, refine=True, n_refine=5, random_state=42)
    best_centroids, labels = hs.fit(X, k=4, init='kmeans++', verbose=True)

    print('\nMelhor WCSS encontrado:', hs.best_score_)
    # some simple output
    for i, c in enumerate(best_centroids):
        print(f"Centroide {i}: {c}")

    # opcional: salvar os centroides
    np.savetxt('hs_centroids.txt', best_centroids)
    print('\nCentroides salvos em hs_centroids.txt')
