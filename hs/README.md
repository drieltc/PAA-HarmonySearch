Harmony Search para MSSC (K-Means objective)

Arquivos:
- `harmony_search.py`: implementação da heurística Harmony Search adaptada para minimizar WCSS.
- `run_hs.py`: script de exemplo que gera dados sintéticos e executa a busca.

Dependências:
- `numpy` (requerido)

Exemplo de execução:

```bash
python3 hs/run_hs.py
```

Parâmetros importantes (no construtor de `HarmonySearchClustering`):
- `hms`: tamanho da memória (ex.: 10-30)
- `hmcr`: taxa de consideração da memória (ex.: 0.7-0.99)
- `par`: taxa de pitch adjustment (ex.: 0.1-0.5)
- `bw`: banda para pitch adjustment (fracionária em relação ao alcance dos dados)
- `max_iter`: número de improvisações
- `refine`: se True, aplica algumas iterações de K-Means local para cada nova harmonia

Sugestões:
- Ajuste `hms`, `hmcr`, `par`, `bw` de acordo com o problema/instâncias reais.
- Para instâncias reais, chame `hs.fit(X, k, init='kmeans++')` em que `X` é um ndarray `n x d`.

# Instruções de Execução

## Pré-requisitos

### Python e ambiente virtual
O projeto requer Python 3.7+ com as seguintes dependências:
- `numpy` (essencial para o HS)
- `scikit-learn` (para KMeans baseline e ARI)
- `matplotlib` e `pandas` (para plots e CSV no benchmark)

**Status do seu ambiente:**
- Já existe um ambiente virtual configurado em `.venv`
- As dependências já estão instaladas neste ambiente

## Como rodar — 3 opções

### Opção 1: Rodar exemplo rápido (dados sintéticos)

Testes iniciais — sem dependências complexas, apenas `numpy`:

```bash
python3 hs/run_hs.py
```

**Saída esperada:**
```
Inicial: best_score=787.3145
it=1: new best_score=569.5705
it=2: new best_score=349.5680
it=4: new best_score=349.4812

Melhor WCSS encontrado: 349.48124740740076
Centroide 0: [-0.17651212  0.64371881]
Centroide 1: [ 2.33499097 -0.69194949]
...
Centroides salvos em hs_centroids.txt
```

### Opção 2: Teste rápido no dataset real (pendigits)

Compara HS com KMeans no dataset pendigits.tra:

```bash
.venv/bin/python hs/run_hs_pendigits.py
```

**Saída esperada:**
```
Loaded pendigits: (7494, 16) labels: [0 1 2 3 4 5 6 7 8 9]
k (n classes) = 10
Inicial: best_score=5188.9923
...
HS WCSS: 3426.2004
KMeans inertia (sklearn): 3451.9461
Adjusted Rand Index (HS vs true labels): 0.5326
Adjusted Rand Index (KMeans vs true labels): 0.5889
```

**Arquivos gerados:**
- `hs/hs_pendigits_centroids.txt` — centroides (10 x 16)
- `hs/hs_pendigits_labels.txt` — labels (7494 pontos)

### Opção 3: Benchmark completo (recomendado para relatório)

Executa grid de parâmetros, gera plots e dados para relatório:

```bash
.venv/bin/python hs/benchmark_hs.py
```

**Saída esperada:**
```
Loaded (7494, 16)
KMeans: WCSS=3451.9461, ARI=0.5889, time=0.10s

Running HS with {'hms': 15, 'hmcr': 0.95, 'par': 0.2, 'bw': 0.02, 'max_iter': 100}
Result: {'hms': 15, ...., 'wcss': 3417.3250, 'ari': 0.5326, 'time_s': 4.50}
...

Benchmark finished. Outputs in relatorio_hs/report_data
Plots in relatorio_hs/report_data/plots
```

**Arquivos gerados em `hs/report_data/`:**
- `hs_benchmark_results.csv` — todas as configurações testadas
- `hs_benchmark_best.json` — melhor resultado (centroides + métricas)
- `baseline_kmeans.json` — baseline KMeans
- `summary_for_report.csv` — resumo para incluir no relatório
- `plots/wcss_vs_configs.png` — gráfico WCSS vs configurações
- `plots/ari_vs_configs.png` — gráfico ARI vs configurações
