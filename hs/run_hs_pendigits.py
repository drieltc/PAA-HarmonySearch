import numpy as np
import os
from harmony_search import HarmonySearchClustering

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'pendigits.tra'))

def load_pendigits(path):
    # values separated by comma, possibly spaces. Last column is label
    data = np.loadtxt(path, delimiter=',', skiprows=0)
    # handle case of trailing spaces: loadtxt handles
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y

if __name__ == '__main__':
    X, y = load_pendigits(DATA_PATH)
    print('Loaded pendigits:', X.shape, 'labels:', np.unique(y))

    # scale to [0,1]
    X_scaled = X / 100.0

    k = len(np.unique(y))
    print('k (n classes) =', k)

    hs = HarmonySearchClustering(hms=30, hmcr=0.95, par=0.3, bw=0.02, max_iter=200, refine=True, n_refine=5, random_state=1)
    best_centroids, labels_hs = hs.fit(X_scaled, k=k, init='kmeans++', verbose=True)
    wcss_hs = hs.best_score_
    print('\nHS WCSS:', wcss_hs)

    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=1)
    labels_km = km.fit_predict(X_scaled)
    # compute WCSS (inertia)
    wcss_km = km.inertia_
    print('KMeans inertia (sklearn):', wcss_km)
    ari = adjusted_rand_score(y, labels_hs)
    print('Adjusted Rand Index (HS vs true labels):', ari)
    ari_km = adjusted_rand_score(y, labels_km)
    print('Adjusted Rand Index (KMeans vs true labels):', ari_km)

    # save results
    np.savetxt('hs_pendigits_centroids.txt', best_centroids)
    np.savetxt('hs_pendigits_labels.txt', labels_hs, fmt='%d')
    print('Resultados salvos: hs_pendigits_centroids.txt, hs_pendigits_labels.txt')
