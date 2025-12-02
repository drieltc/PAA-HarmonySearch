"""
benchmark_hs.py — Benchmark Completo com Varredura de Parâmetros

**Propósito:**
  Executa um benchmark completo do Harmony Search em pendigits.tra variando parâmetros.
  Gera resultados, gráficos e tabelas prontos para incluir no relatório.
  Permite análise de desempenho vs configuração e comparação com KMeans.

**Pipeline do benchmark:**

  1. **Carregamento de dados**
     - Lê pendigits.tra: 7494 amostras, 16 features, 10 classes
     - Normaliza para [0,1] (divide por 100)

  2. **Baseline KMeans (sklearn)**
     - Executa KMeans++ com 10 inicializações
     - Mede: WCSS (inertia), ARI (vs labels verdadeiros), tempo

  3. **Grid de configurações HS**
     - Varre: hms ∈ {15, 30}
     - Varre: par ∈ {0.2, 0.4}
     - Varre: bw ∈ {0.02}
     - Varre: hmcr=0.95 (fixo)
     - Varre: max_iter=100 (fixo)
     - Total: 4 configurações

  4. **Execução HS por configuração**
     Para cada configuração:
       - Cria instância HarmonySearchClustering
       - Executa fit() com init='kmeans++'
       - Mede: WCSS, ARI, tempo de execução
       - Se WCSS < melhor anterior: atualiza "melhor"

  5. **Geração de saídas**
     - CSV com resultados por configuração (hs_benchmark_results.csv)
     - JSON com melhor resultado incluindo centroides (hs_benchmark_best.json)
     - JSON com baseline KMeans (baseline_kmeans.json)
     - CSV resumido para relatório (summary_for_report.csv)
     - Plots: WCSS vs configs, ARI vs configs

**Estrutura de saída (relatorio_hs/report_data/):**
  
  ├── hs_benchmark_results.csv         # Tabela: hms, par, bw, hmcr, max_iter, wcss, ari, time_s
  ├── hs_benchmark_best.json           # Melhor: centroides (JSON), wcss, ari, cfg
  ├── baseline_kmeans.json             # Baseline: wcss, ari, time_s
  ├── summary_for_report.csv           # Resumo 1-linha: kmeans vs hs_best
  └── plots/
      ├── wcss_vs_configs.png          # Linha plot: WCSS vs config index
      └── ari_vs_configs.png           # Bar plot: ARI vs config index

**Como usar os resultados:**
  - CSV e JSON prontos para análise em pandas/jupyter
  - PNGs prontos para incluir em figuras LaTeX
  - summary_for_report.csv copiável direto para tabela em LaTeX

**Como customizar:**
  - Editar linhas ~50-58 (def de grid) para varrer outros parâmetros
  - Aumentar max_iter de cada execução para mais qualidade
  - Adicionar mais configurations ao grid (vai aumentar tempo total)

**Como rodar:**
  ```bash
  cd /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho
  .venv/bin/python hs/benchmark_hs.py
  ```

**Tempo esperado:**
  ~1-2 minutos (4 configurações x 200s cada, mais KMeans baseline + plots)

**Exemplo de grid expandido (para busca maior):**
  ```python
  for hms in [10, 20, 30, 40]:
      for hmcr in [0.80, 0.90, 0.95]:
          for par in [0.1, 0.2, 0.3, 0.4, 0.5]:
              for bw in [0.01, 0.02, 0.05]:
                  for max_iter in [100, 200, 500]:
                      # isso daria 4*3*5*3*3 = 540 configurações
                      # tempo: várias horas
  ```
"""

import os
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# ensure harmony_search module is importable
here = os.path.dirname(__file__)
if here not in os.sys.path:
    os.sys.path.insert(0, here)

from harmony_search import HarmonySearchClustering

DATA_PATH = os.path.abspath(os.path.join(here, '..', 'data', 'pendigits.tra'))
OUT_DIR = os.path.join(here, 'report_data')
os.makedirs(OUT_DIR, exist_ok=True)
PLOTS_DIR = os.path.join(OUT_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_pendigits(path):
    """
    Carrega dataset pendigits.
    
    Parâmetros:
        path (str): caminho ao arquivo
    
    Retorna:
        X (ndarray, shape (7494, 16)): features brutos (0-100)
        y (ndarray, shape (7494,)): rótulos verdadeiros (0-9)
    """
    data = np.loadtxt(path, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y


def wcss_from_centroids(centroids, X):
    """Calcula WCSS para fins de verificação (redundante com HS._wcss, uso interno)."""
    diff = X[:, None, :] - centroids[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return float(np.sum(np.min(dist2, axis=1)))


if __name__ == '__main__':
    X, y = load_pendigits(DATA_PATH)
    print('Loaded', X.shape)
    X = X / 100.0
    k = len(np.unique(y))

    # baseline KMeans (sklearn)
    t0 = time.time()
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=1)
    labels_km = km.fit_predict(X)
    t_km = time.time() - t0
    wcss_km = km.inertia_
    ari_km = adjusted_rand_score(y, labels_km)
    print('KMeans: WCSS=%.4f, ARI=%.4f, time=%.2fs' % (wcss_km, ari_km, t_km))

    # parameter grid (kept small to run fast)
    grid = []
    for hms in [15, 30]:
        for par in [0.2, 0.4]:
            for bw in [0.02]:
                grid.append({'hms': hms, 'hmcr': 0.95, 'par': par, 'bw': bw, 'max_iter': 100})

    results = []
    best_overall = None

    for cfg in grid:
        print('\nRunning HS with', cfg)
        hs = HarmonySearchClustering(hms=cfg['hms'], hmcr=cfg['hmcr'], par=cfg['par'], bw=cfg['bw'], max_iter=cfg['max_iter'], refine=True, n_refine=5, random_state=1)
        t0 = time.time()
        centroids, labels_hs = hs.fit(X, k=k, init='kmeans++', verbose=False)
        t_run = time.time() - t0
        wcss_hs = hs.best_score_
        ari_hs = adjusted_rand_score(y, labels_hs)

        res = dict(cfg)
        res.update({'wcss': wcss_hs, 'ari': ari_hs, 'time_s': t_run})
        results.append(res)
        print('Result:', res)

        if best_overall is None or wcss_hs < best_overall['wcss']:
            best_overall = {'centroids': centroids.tolist(), 'wcss': wcss_hs, 'ari': ari_hs, 'cfg': cfg}

    # save results to CSV and JSON
    df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, 'hs_benchmark_results.csv')
    df.to_csv(csv_path, index=False)
    json_path = os.path.join(OUT_DIR, 'hs_benchmark_best.json')
    with open(json_path, 'w') as f:
        json.dump(best_overall, f, indent=2)

    # save baseline info
    baseline = {'kmeans': {'wcss': float(wcss_km), 'ari': float(ari_km), 'time_s': float(t_km)}}
    with open(os.path.join(OUT_DIR, 'baseline_kmeans.json'), 'w') as f:
        json.dump(baseline, f, indent=2)

    # plots
    plt.figure(figsize=(6,4))
    plt.plot(df.index, df['wcss'], marker='o', label='HS WCSS')
    plt.hlines(wcss_km, 0, len(df)-1, colors='r', linestyles='--', label='KMeans WCSS')
    plt.xlabel('config index')
    plt.ylabel('WCSS')
    plt.legend()
    plt.tight_layout()
    plot1 = os.path.join(PLOTS_DIR, 'wcss_vs_configs.png')
    plt.savefig(plot1)
    plt.close()

    # bar of ARI
    plt.figure(figsize=(6,4))
    plt.bar(range(len(df)), df['ari'], label='HS ARI')
    plt.hlines(ari_km, -0.5, len(df)-0.5, colors='r', linestyles='--', label='KMeans ARI')
    plt.xlabel('config index')
    plt.ylabel('Adjusted Rand Index')
    plt.legend()
    plt.tight_layout()
    plot2 = os.path.join(PLOTS_DIR, 'ari_vs_configs.png')
    plt.savefig(plot2)
    plt.close()

    # final summary CSV for report (contains baseline + best HS)
    summary = {
        'kmeans_wcss': float(wcss_km),
        'kmeans_ari': float(ari_km),
        'kmeans_time_s': float(t_km),
        'hs_best_wcss': float(best_overall['wcss']),
        'hs_best_ari': float(best_overall['ari']),
        'hs_best_cfg': best_overall['cfg']
    }
    summary_csv = os.path.join(OUT_DIR, 'summary_for_report.csv')
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)

    print('\nBenchmark finished. Outputs in', OUT_DIR)
    print('Plots in', PLOTS_DIR)
