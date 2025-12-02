"""
run_hs_pendigits.py — Teste em Dataset Real (Pendigits)

**Propósito:**
  Executa Harmony Search em um dataset real (pendigits.tra) e compara com K-Means.
  Permite validação do HS em dados reais com rótulos conhecidos.

**Dataset (pendigits.tra):**
  - Fonte: UCI Machine Learning Repository (dataset Pen-Digits)
  - Tamanho: 7494 amostras, 16 features, 10 classes (dígitos 0-9)
  - Features: 16 valores (0-100) representando traços de caneta digitalizados
  - Classes: dígitos manuscritos 0-9 com rótulos verdadeiros conhecidos
  - Formato: CSV com 17 colunas (16 features + 1 label na última coluna)

**O que faz:**
  1. Carrega dados de `../data/pendigits.tra`
  2. Normaliza features para [0,1] (divide por 100)
  3. Define k = número de classes (10)
  4. Executa HS com parâmetros específicos
  5. Executa KMeans como baseline (sklearn)
  6. Calcula métricas: WCSS, ARI (Adjusted Rand Index)
  7. Compara desempenho entre HS e KMeans
  8. Salva centroides e labels em arquivos .txt

**Parâmetros do HS:**
  - hms=30: 30 harmonias em memória
  - hmcr=0.95: forte preferência por valores memorizados
  - par=0.3: pitch adjustment moderado
  - bw=0.02: ajuste fino (2% do intervalo)
  - max_iter=200: 200 improvisações
  - refine=True: refinamento K-Means em cada improviso
  - n_refine=5: 5 iterações K-Means por improviso
  - random_state=1: reprodutível

**Saída esperada:**
  ```
  Loaded pendigits: (7494, 16) labels: [0 1 2 3 4 5 6 7 8 9]
  k (n classes) = 10
  Inicial: best_score=5188.9923
  it=1: new best_score=4080.1911
  ...
  HS WCSS: 3426.2004
  KMeans inertia (sklearn): 3451.9461
  Adjusted Rand Index (HS vs true labels): 0.5326
  Adjusted Rand Index (KMeans vs true labels): 0.5889
  Resultados salvos: hs_pendigits_centroids.txt, hs_pendigits_labels.txt
  ```

**Interpretação dos resultados:**
  - WCSS: medida de compactação de clusters (menor = melhor para objetivo MSSC)
  - ARI: concordância com rótulos verdadeiros (0.53 = razoável, 1.0 = perfeito)
  - Se HS WCSS < KMeans WCSS: HS encontrou partição mais compacta
  - Comparação ARI: WCSS otimizado ≠ concordância com classes verdadeiras

**Arquivos gerados:**
  - hs_pendigits_centroids.txt: matriz (10, 16) com 10 centroides
  - hs_pendigits_labels.txt: vetor (7494,) com cluster assignment

**Como rodar:**
  ```bash
  cd /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho
  .venv/bin/python hs/run_hs_pendigits.py
  ```

**Tempo esperado:**
  ~10-15 segundos (HS em dataset real é mais lento)

**Próximos passos:**
  - Aumentar `max_iter` e/ou `hms` para possível melhora de WCSS
  - Variar `par` e `bw` para ajuste fino
  - Rodar múltiplas seeds para estatística robusta (média ± std)
  - Usar benchmark_hs.py para varredura completa de parâmetros
"""

import numpy as np
import os
from harmony_search import HarmonySearchClustering

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'pendigits.tra'))

def load_pendigits(path):
    """
    Carrega dataset pendigits do arquivo CSV.
    
    Formato esperado:
      - Linhas de números separados por vírgula
      - 16 primeiras colunas: features (0-100)
      - Última coluna: rótulo de classe (0-9)
    
    Parâmetros:
        path (str): caminho absoluto ao arquivo pendigits.tra
    
    Retorna:
        X (ndarray, shape (7494, 16)): dados brutos (0-100)
        y (ndarray, shape (7494,)): rótulos verdadeiros (0-9)
    """
    data = np.loadtxt(path, delimiter=',', skiprows=0)
    X = data[:, :-1]  # todas as colunas exceto a última
    y = data[:, -1].astype(int)  # última coluna como inteiros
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
