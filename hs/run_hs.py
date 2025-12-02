"""
run_hs.py — Exemplo Rápido com Dados Sintéticos

**Propósito:**
  Demonstração rápida da heurística Harmony Search em um problema sintético simples.
  Ideal para validar a instalação e entender o comportamento básico.

**Dataset:**
  - Gerado sinteticamente usando `make_blobs()` (scipy/sklearn-like)
  - Características:
    * 300 pontos em 2D
    * 4 clusters naturais (centros aleatórios, espalhamento controlado)
    * Todos os clusters com mesmo espalhamento (spread=0.8)
  
**O que faz:**
  1. Gera os dados sintéticos (sem salvar)
  2. Cria instância de HarmonySearchClustering com parâmetros padrão
  3. Executa fit() para encontrar 4 clusters
  4. Imprime os melhores centroides encontrados
  5. Salva os centroides em 'hs_centroids.txt'

**Parâmetros do HS (ajustáveis):**
  - hms=15: tamanho memória (15 harmonias mantidas)
  - hmcr=0.95: 95% de chance de usar valor da memória
  - par=0.4: 40% de chance de fazer pitch adjustment
  - bw=0.05: amplitude do ajuste = 5% do intervalo de dados
  - max_iter=300: até 300 improvisações
  - refine=True: refinar cada improvisação com K-Means
  - n_refine=5: 5 iterações de K-Means por improviso
  - random_state=42: reprodutibilidade

**Saída esperada:**
  ```
  Inicial: best_score=787.3145
  it=1: new best_score=569.5705
  it=2: new best_score=349.5680
  it=4: new best_score=349.4812

  Melhor WCSS encontrado: 349.48124740740076
  Centroide 0: [-0.17651212  0.64371881]
  Centroide 1: [ 2.33499097 -0.69194949]
  Centroide 2: [-3.38104704  1.25041593]
  Centroide 3: [-0.5372421  -5.28406612]

  Centroides salvos em hs_centroids.txt
  ```

**Interpretação:**
  - "best_score" melhora com as iterações (quanto menor, melhor)
  - Iterações onde não há melhora não são impressas (otimização do verbose)
  - Centroides finais são os pontos "representativos" de cada cluster
  - WCSS final é a soma das distâncias quadradas de cada ponto ao seu centroide

**Como rodar:**
  ```bash
  cd /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho
  python3 hs/run_hs.py
  ```

**Tempo esperado:**
  ~2-3 segundos (muito rápido, pois são poucos dados)

**Próximos passos:**
  - Modificar `make_blobs()` para mais/menos pontos, dimensões, clusters
  - Aumentar `max_iter` para ver se melhora mais o WCSS
  - Variar parâmetros (hms, hmcr, par, bw) e observar efeito
  - Rodar `run_hs_pendigits.py` para testar em dados reais
"""

import numpy as np
from harmony_search import HarmonySearchClustering


def make_blobs(n_samples=300, centers=3, dim=2, spread=1.0, seed=None):
    """
    Gera dataset sintético de clusters gaussianos.
    
    Parâmetros:
        n_samples (int): número total de pontos
        centers (int): número de centros (clusters)
        dim (int): dimensionalidade
        spread (float): desvio padrão de cada cluster
        seed (int): seed para reprodutibilidade
    
    Retorna:
        X (ndarray, shape (n_samples, dim)): dados
        y (ndarray, shape (n_samples,)): rótulos verdadeiros (0 a centers-1)
    """
    rng = np.random.RandomState(seed)
    points_per = n_samples // centers
    X = []
    y = []
    for i in range(centers):
        # Centro aleatório em [-5, 5]^dim
        center = rng.randn(dim) * 5.0
        # Pontos gaussianos ao redor do centro
        pts = center + rng.randn(points_per, dim) * spread
        X.append(pts)
        y += [i] * points_per
    X = np.vstack(X)
    y = np.array(y)
    return X, y



if __name__ == '__main__':
    # Gera dados: 300 pontos, 4 clusters, 2D, espalhamento controlado
    X, y_true = make_blobs(n_samples=300, centers=4, dim=2, spread=0.8, seed=42)

    # Cria e executa HS
    hs = HarmonySearchClustering(
        hms=15, 
        hmcr=0.95, 
        par=0.4, 
        bw=0.05, 
        max_iter=300, 
        refine=True, 
        n_refine=5, 
        random_state=42
    )
    best_centroids, labels = hs.fit(X, k=4, init='kmeans++', verbose=True)

    print('\nMelhor WCSS encontrado:', hs.best_score_)
    # Imprime cada centroide
    for i, c in enumerate(best_centroids):
        print(f"Centroide {i}: {c}")

    # Salva os centroides para análise posterior
    np.savetxt('hs_centroids.txt', best_centroids)
    print('\nCentroides salvos em hs_centroids.txt')
