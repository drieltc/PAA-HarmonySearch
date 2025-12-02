"""
Implementação de Harmony Search para o Problema de Agrupamento Mínima Soma de Quadrados (MSSC).

Este módulo implementa uma adaptação da heurística metaheurística Harmony Search (HS) para
resolver o problema MSSC, que busca minimizar a soma dos quadrados das distâncias 
intra-cluster (WCSS - Within-Cluster Sum of Squares), também conhecida como inércia.

Referências:
  - Geem, Z. W., Kim, J. H., & Loganathan, G. V. (2001). "A new heuristic optimization 
    algorithm: harmony search". Simulation, 76(2), 60-68.
  - Adaptação para agrupamento: representação contínua de centroides (k x d).
  - Refinamento híbrido: cada solução improvisada é refinada com K-Means local.

Problema MSSC:
  - Entrada: conjunto X de n pontos em ℝ^d, número de clusters k
  - Saída: partição de X em k clusters que minimiza WCSS
  - Função objetivo: min Σ(i=1 a k) Σ(x ∈ C_i) ||x - μ_i||²
    onde μ_i é o centroide do cluster C_i

Harmony Search (conceito básico):
  1. Memória de Harmonias (HM): matriz com k harmonias (soluções), cada uma com k centroides
  2. Improviso: gera nova harmonia considerando (com probabilidades) valores da memória, ajustes pequenos
  3. Avaliação: calcula WCSS da nova harmonia
  4. Atualização: substitui pior harmonia se nova for melhor
  5. Repete até convergência ou máximo de iterações

Adaptação para MSSC:
  - Representação: harmonia = matriz (k, d) de k centroides em ℝ^d
  - Espaço: contínuo, limitado pelo envelope dos dados
  - HMCR: probabilidade de usar valor da memória vs. aleatório
  - PAR: probabilidade de fazer pequeno ajuste (pitch adjustment) no valor escolhido
  - Refinamento: após improviso, aplica K-Means local para melhorar localmente
"""

import numpy as np

class HarmonySearchClustering:
    """
    Heurística Harmony Search adaptada para minimizar WCSS (MSSC clustering).

    **Representação de solução (Harmonia):**
        - Matriz de shape (k, d) contendo k centroides, cada um em ℝ^d
        - Cada dimensão é limitada ao intervalo [min, max] observado nos dados

    **Parâmetros principais:**
        hms (int): Tamanho da Memória de Harmonias
            - Número de soluções mantidas em memória (típico: 10-50)
            - Maior hms = mais diversidade, maior custo computacional
        
        hmcr (float, 0-1): Harmony Memory Consideration Rate
            - Probabilidade de usar um valor da memória ao improviso
            - 0.95 = 95% chance de reuso, 5% chance aleatória
            - Típico: 0.7-0.99; maiores favorecem exploração da memória
        
        par (float, 0-1): Pitch Adjustment Rate
            - Probabilidade de fazer pequeno ajuste em valor escolhido da memória
            - Aplica ruído aleatório limitado por bandwidth (bw)
            - Típico: 0.1-0.5; maior par = mais mutação local
        
        bw (float): Bandwidth para ajuste de tom (pitch adjustment)
            - Amplitude do ruído adicionado (fração do alcance da dimensão)
            - Exemplo: bw=0.02 adiciona ±0.02*(max-min) de ruído
            - Típico: 0.005-0.1; maior bw = maior exploração local
        
        max_iter (int): Número máximo de iterações (improvisações)
            - Tipicamente 100-2000 dependendo de complexidade
            - Maior = melhor qualidade, maior tempo de execução
        
        refine (bool): Se True, aplica refinamento K-Means local
            - Após improviso, executa n_refine iterações de K-Means
            - Melhora localmente a solução improvisada
            - Recomendado: True (híbrido HS+KMeans)
        
        n_refine (int): Número de iterações K-Means por improviso
            - Usado quando refine=True
            - Típico: 3-10; maior = mais refinamento mas mais tempo
        
        random_state (int or None): Seed para reprodutibilidade
            - None = comportamento não-determinístico
            - Inteiro = comportamento reprodutível

    **Atributos após fit():**
        best_centroids_ (ndarray, shape (k,d)): Melhores centroides encontrados
        best_score_ (float): Melhor WCSS encontrado
        labels_ (ndarray, shape (n,)): Atribuição de clusters para os dados
        hm (ndarray, shape (hms,k,d)): Memória de harmonias final
        hm_scores (ndarray, shape (hms,)): WCSS de cada harmonia em hm

    **Métodos principais:**
        fit(X, k, init='random', verbose=False)
            - Treina o HS no dataset X para k clusters
            - init: 'random' ou 'kmeans++' para inicialização
            - verbose: imprime progresso a cada melhora
            - Retorna: (centroides, labels)
        
        predict(X_new)
            - Atribui pontos novos aos clusters encontrados
            - Retorna: labels para os novos pontos
        
        score(X)
            - Calcula WCSS dos dados X com centroides encontrados
            - Retorna: valor float de WCSS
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
        """
        Calcula Within-Cluster Sum of Squares (WCSS) para um conjunto de centroides.
        
        **Fórmula:** WCSS = Σ(i=0 a n-1) ||x_i - centroide_mais_próximo||²
        
        Algoritmo:
          1. Calcula distâncias euclidianas (quadradas) de todos os pontos a todos os centroides
          2. Para cada ponto, toma a menor distância (ao centroide mais próximo)
          3. Soma todas essas distâncias mínimas
        
        **Parâmetros:**
            centroids (ndarray, shape (k,d)): k centroides no espaço d-dimensional
            X (ndarray, shape (n,d)): n pontos de dados
        
        **Retorna:**
            float: valor de WCSS (sempre >= 0)
        
        **Complexidade:** O(n*k*d) — linear em n e k, quadrático em d
        """
        # Broadcasting eficiente: X[:, None, :] shape (n,1,d) - centroids[None, :, :] shape (1,k,d)
        diff = X[:, None, :] - centroids[None, :, :]  # shape (n,k,d): diferenças vetoriais
        dist2 = np.sum(diff * diff, axis=2)  # shape (n,k): distâncias quadradas
        min_dist2 = np.min(dist2, axis=1)  # shape (n,): menor distância por ponto
        return float(np.sum(min_dist2))  # scalar: soma das menores distâncias

    def _assign_labels(self, centroids, X):
        """
        Atribui cada ponto de dados ao cluster do centroide mais próximo.
        
        Algoritmo (etapa de atribuição do K-Means):
          1. Para cada ponto, calcula distâncias a todos os centroides
          2. Seleciona o índice do centroide com menor distância
        
        **Parâmetros:**
            centroids (ndarray, shape (k,d)): k centroides
            X (ndarray, shape (n,d)): n pontos
        
        **Retorna:**
            ndarray, shape (n,): labels[i] = índice do cluster do ponto i
        
        **Complexidade:** O(n*k*d)
        """
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        return np.argmin(dist2, axis=1)

    def _recompute_centroids(self, labels, X, k, centroids_old):
        """
        Recalcula os centroides como a média dos pontos em cada cluster (etapa do K-Means).
        
        Algoritmo:
          1. Para cada cluster c de 0 a k-1:
            - Encontra todos os pontos com labels[i] == c
            - Se cluster não-vazio: centroide = média desses pontos
            - Se cluster vazio: mantém centroide anterior (evita collapse)
        
        **Parâmetros:**
            labels (ndarray, shape (n,)): atribuição atual de clusters
            X (ndarray, shape (n,d)): dados
            k (int): número de clusters
            centroids_old (ndarray, shape (k,d)): centroides anteriores (para fallback)
        
        **Retorna:**
            ndarray, shape (k,d): novos centroides recalculados
        
        **Nota:** Se algum cluster ficar vazio, mantém o centroide anterior para evitar colapso.
        
        **Complexidade:** O(n*d + k*d) = O(n*d)
        """
        d = X.shape[1]
        centroids = np.zeros((k, d), dtype=float)
        for c in range(k):
            idx = np.where(labels == c)[0]
            if idx.size == 0:
                # Cluster vazio: manter centroide anterior
                centroids[c] = centroids_old[c]
            else:
                # Cluster não-vazio: calcular média
                centroids[c] = np.mean(X[idx], axis=0)
        return centroids

    def _kmeans_refine(self, centroids, X, n_iter=3):
        """
        Refinamento local: executa n_iter iterações de K-Means (Lloyd) no lugar atual.
        
        Algoritmo (iterações de Lloyd):
          Para cada iteração:
            1. Atribui pontos aos centroides mais próximos (assign_labels)
            2. Recalcula centroides como média dos pontos (recompute_centroids)
        
        Objetivo: melhorar localmente a solução improvisada (busca local/vizinhança).
        
        **Parâmetros:**
            centroids (ndarray, shape (k,d)): centroides iniciais
            X (ndarray, shape (n,d)): dados
            n_iter (int): número de iterações K-Means a executar
        
        **Retorna:**
            ndarray, shape (k,d): centroides refinados
        
        **Complexidade:** O(n_iter * n * k * d)
        
        **Nota:** Geralmente 3-10 iterações são suficientes para bom refinamento local.
        """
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
        Treina o Harmony Search no dataset X para encontrar k clusters.
        
        **Pipeline de execução:**
        
          1. **Inicialização da Memória de Harmonias (HM)**
             - Cria hms harmonias (soluções iniciais)
             - Primeira (se init='kmeans++'): usa K-Means++ para boa dispersão inicial
             - Restantes: aleatórias dentro do envelope dos dados
             - Avalia WCSS de cada harmonia
        
          2. **Loop de Improvisações** (até max_iter iterações)
             Para cada improviso:
               a) Gera nova harmonia (improvisação):
                  - Para cada dimensão de cada centroide:
                    * Com prob. hmcr: pega valor de harmonia aleatória em HM
                      - Com prob. par: ajusta com pitch adjustment (ruído limitado por bw)
                    * Com prob. (1-hmcr): escolhe valor aleatório no intervalo dos dados
                    * Limita valores ao intervalo [bounds_min, bounds_max]
               
               b) Refina a harmonia (opcional, se refine=True):
                  - Executa n_refine iterações de K-Means local
               
               c) Avalia WCSS da nova harmonia
               
               d) Atualiza HM:
                  - Se WCSS_novo < WCSS_pior: substitui pior harmonia pela nova
                  - Se WCSS_novo < WCSS_melhor: atualiza melhor encontrado
        
          3. **Finalização**
             - Atribui todos os pontos ao cluster mais próximo (usando melhores centroides)
             - Retorna centroides e labels
        
        **Parâmetros:**
            X (ndarray, shape (n,d)): matriz de dados (n pontos, d dimensões)
            k (int): número de clusters desejado
            init (str): estratégia de inicialização ('random' ou 'kmeans++')
            verbose (bool): se True, imprime progresso a cada melhora
        
        **Retorna:**
            (centroids, labels): tupla contendo
              - centroids: ndarray shape (k,d) com os melhores centroides
              - labels: ndarray shape (n,) com atribuição de clusters para cada ponto
        
        **Atributos modificados (acessíveis após fit):**
            best_centroids_: melhores centroides encontrados
            best_score_: melhor WCSS encontrado
            labels_: atribuição final de clusters
            hm: memória de harmonias final
            hm_scores: WCSS de cada harmonia em hm
        
        **Complexidade:** O(max_iter * hms * k * d * n)
          - Dominado por: avaliações de WCSS (cada uma O(n*k*d))
          - max_iter iterações, cada uma pode fazer refine + avaliação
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
