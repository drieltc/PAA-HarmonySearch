import numpy as np

class HarmonySearchClustering:
    """
    Heurística Harmony Search para o problema MSSC (K-means objective WCSS).

    Representação: um vetor contínuo contendo as posições dos k centroides (forma: k x d).
    Dado um conjunto de centroides, cada ponto é atribuído ao centroide mais próximo
    e a função objetivo é a soma dos quadrados das distâncias (WCSS).

    Parâmetros principais:
    - hms: Harmony Memory Size
    - hmcr: Harmony Memory Consideration Rate
    - par: Pitch Adjustment Rate
    - bw: Bandwidth usado na pitch adjustment (escala absoluta por dimensão)
    - max_iter: número máximo de improvisações
    - refine: se True, aplica algumas iterações de Lloyd (K-Means) local para refinar cada harmonia improvisada
    - n_refine: número de iterações de refinamento local
    """

    def __init__(self, hms=10, hmcr=0.9, par=0.3, bw=0.01, max_iter=1000, refine=True, n_refine=3, random_state=None):
        self.hms = int(hms)
        self.hmcr = float(hmcr)
        self.par = float(par)
        self.bw = float(bw)
        self.max_iter = int(max_iter)
        self.refine = bool(refine)
        self.n_refine = int(n_refine)
        self.random_state = np.random.RandomState(random_state)

        # will be set on fit
        self.hm = None             # harmony memory: array shape (hms, k, d)
        self.hm_scores = None      # objective values (WCSS) for each harmony
        self.k = None
        self.d = None
        self.bounds_min = None
        self.bounds_max = None

    def _wcss(self, centroids, X):
        # centroids: (k,d), X: (n,d)
        # compute squared distances to nearest centroid and sum
        # efficient broadcasting
        diff = X[:, None, :] - centroids[None, :, :]  # (n,k,d)
        dist2 = np.sum(diff * diff, axis=2)  # (n,k)
        min_dist2 = np.min(dist2, axis=1)
        return float(np.sum(min_dist2))

    def _assign_labels(self, centroids, X):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        return np.argmin(dist2, axis=1)

    def _recompute_centroids(self, labels, X, k, centroids_old):
        d = X.shape[1]
        centroids = np.zeros((k, d), dtype=float)
        for c in range(k):
            idx = np.where(labels == c)[0]
            if idx.size == 0:
                # empty cluster: keep old centroid
                centroids[c] = centroids_old[c]
            else:
                centroids[c] = np.mean(X[idx], axis=0)
        return centroids

    def _kmeans_refine(self, centroids, X, n_iter=3):
        c = centroids.copy()
        for _ in range(n_iter):
            labels = self._assign_labels(c, X)
            c = self._recompute_centroids(labels, X, c.shape[0], c)
        return c

    def _initialize_hm(self, X, k, init='random'):
        n, d = X.shape
        self.k = k
        self.d = d
        # bounds per dimension
        self.bounds_min = np.min(X, axis=0)
        self.bounds_max = np.max(X, axis=0)

        hm = np.zeros((self.hms, k, d), dtype=float)
        for i in range(self.hms):
            if init == 'kmeans++' and i == 0:
                # use kmeans++ to generate first harmony
                hm[i] = self._kmeanspp_centroids(X, k)
            else:
                # random centroids sampled uniformly in data bounding box
                rand = self.random_state.rand(k, d)
                hm[i] = self.bounds_min + rand * (self.bounds_max - self.bounds_min)
        # compute scores
        scores = np.array([self._wcss(hm[i], X) for i in range(self.hms)])
        return hm, scores

    def _kmeanspp_centroids(self, X, k):
        # simple kmeans++ initialization returning centroids (k,d)
        n, d = X.shape
        centroids = np.zeros((k, d), dtype=float)
        # choose first uniformly
        idx = self.random_state.randint(0, n)
        centroids[0] = X[idx]
        if k == 1:
            return centroids
        # distances
        dist2 = np.sum((X - centroids[0])**2, axis=1)
        for i in range(1, k):
            probs = dist2 / np.sum(dist2)
            idx = self.random_state.choice(n, p=probs)
            centroids[i] = X[idx]
            new_dist2 = np.sum((X - centroids[i])**2, axis=1)
            dist2 = np.minimum(dist2, new_dist2)
        return centroids

    def fit(self, X, k, init='random', verbose=False):
        """
        Ajusta o Harmony Search ao conjunto X para formar k clusters.
        Retorna os melhores centroides encontrados e labels para X.
        """
        X = np.asarray(X, dtype=float)
        self.k = int(k)
        n, d = X.shape
        self.d = d
        # initialize HM
        self.hm, self.hm_scores = self._initialize_hm(X, self.k, init=init)

        best_idx = np.argmin(self.hm_scores)
        best = self.hm[best_idx].copy()
        best_score = float(self.hm_scores[best_idx])

        if verbose:
            print(f"Inicial: best_score={best_score:.4f}")

        for it in range(self.max_iter):
            # improvise new harmony
            new = np.zeros((self.k, self.d), dtype=float)
            for ci in range(self.k):
                for dim in range(self.d):
                    if self.random_state.rand() < self.hmcr:
                        # memory consideration: pick a value from a random harmony
                        r = self.random_state.randint(0, self.hms)
                        val = self.hm[r, ci, dim]
                        # pitch adjustment
                        if self.random_state.rand() < self.par:
                            delta = (self.random_state.rand() * 2 - 1) * self.bw * (self.bounds_max[dim] - self.bounds_min[dim])
                            val = val + delta
                    else:
                        # random selection within bounds
                        val = self.bounds_min[dim] + self.random_state.rand() * (self.bounds_max[dim] - self.bounds_min[dim])
                    # clip
                    if val < self.bounds_min[dim]:
                        val = self.bounds_min[dim]
                    if val > self.bounds_max[dim]:
                        val = self.bounds_max[dim]
                    new[ci, dim] = val

            # optional local refinement (K-Means few steps)
            if self.refine:
                new = self._kmeans_refine(new, X, n_iter=self.n_refine)

            new_score = self._wcss(new, X)

            # replace worst harmony if new is better
            worst_idx = np.argmax(self.hm_scores)
            if new_score < self.hm_scores[worst_idx]:
                self.hm[worst_idx] = new
                self.hm_scores[worst_idx] = new_score
                # update best
                if new_score < best_score:
                    best_score = new_score
                    best = new.copy()
                    if verbose:
                        print(f"it={it+1}: new best_score={best_score:.4f}")

        # final assignment
        labels = self._assign_labels(best, X)
        self.best_centroids_ = best
        self.best_score_ = best_score
        self.labels_ = labels
        return best, labels

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self._assign_labels(self.best_centroids_, X)

    def score(self, X):
        # return WCSS for fitted best_centroids_
        return self._wcss(self.best_centroids_, np.asarray(X, dtype=float))
