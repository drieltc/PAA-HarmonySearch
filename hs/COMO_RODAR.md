# Como rodar o projeto Harmony Search para MSSC

## Estrutura do projeto

```
hs/
├── harmony_search.py           # Implementação da heurística
├── run_hs.py                   # Exemplo com dados sintéticos
├── run_hs_pendigits.py         # Teste rápido no dataset pendigits
├── benchmark_hs.py             # Benchmark completo (grid de parâmetros)
├── README.md                   # Instruções básicas
├── report_data/                # Saída do benchmark (resultados para relatório)
│   ├── hs_benchmark_results.csv
│   ├── hs_benchmark_best.json
│   ├── baseline_kmeans.json
│   ├── summary_for_report.csv
│   └── plots/
│       ├── wcss_vs_configs.png
│       └── ari_vs_configs.png
└── requirements.txt            # Dependências (gerado abaixo)
```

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
python3 relatorio_hs/run_hs.py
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
.venv/bin/python relatorio_hs/run_hs_pendigits.py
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
- `relatorio_hs/hs_pendigits_centroids.txt` — centroides (10 x 16)
- `relatorio_hs/hs_pendigits_labels.txt` — labels (7494 pontos)

### Opção 3: Benchmark completo (recomendado para relatório)

Executa grid de parâmetros, gera plots e dados para relatório:

```bash
.venv/bin/python relatorio_hs/benchmark_hs.py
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

**Arquivos gerados em `relatorio_hs/report_data/`:**
- `hs_benchmark_results.csv` — todas as configurações testadas
- `hs_benchmark_best.json` — melhor resultado (centroides + métricas)
- `baseline_kmeans.json` — baseline KMeans
- `summary_for_report.csv` — resumo para incluir no relatório
- `plots/wcss_vs_configs.png` — gráfico WCSS vs configurações
- `plots/ari_vs_configs.png` — gráfico ARI vs configurações

## Como visualizar os resultados

### Ver resumo do benchmark
```bash
cat hs/report_data/summary_for_report.csv
```

### Ver todos os resultados (detalhado)
```bash
cat hs/report_data/hs_benchmark_results.csv
```

### Abrir os gráficos
```bash
# Linux
xdg-open relatorio_hs/report_data/plots/wcss_vs_configs.png
xdg-open relatorio_hs/report_data/plots/ari_vs_configs.png

# macOS
open relatorio_hs/report_data/plots/wcss_vs_configs.png
open relatorio_hs/report_data/plots/ari_vs_configs.png
```

### Ver o melhor resultado em JSON
```bash
cat relatorio_hs/report_data/hs_benchmark_best.json
```

## Como interpretar os resultados

### Métricas principais

**WCSS (Within-Cluster Sum of Squares)**
- Objetivo direto do problema MSSC
- Fórmula: $\sum_{i=1}^{k} \sum_{x \in C_i} \|x - \mu_i\|^2$
- **Interpretação**: quanto menor, melhor (clusters mais compactos)
- Se HS WCSS < KMeans WCSS → HS encontrou uma partição mais coesa

**ARI (Adjusted Rand Index)**
- Mede concordância com as classes verdadeiras (0-10 no dataset pendigits)
- Varia de -1 a 1: 1 = concordância perfeita, 0 = aleatório
- **Interpretação**: não é sinônimo de melhor WCSS (objetivos diferentes)
- WCSS minimiza compactação euclidiana; ARI mede concordância com estrutura conhecida

**Tempo (segundos)**
- Tempo de execução total (em um computador específico)
- HS geralmente leva mais tempo que KMeans (múltiplas improvisações)

### Exemplo de interpretação (resultados do seu benchmark)

```
KMeans:    WCSS=3451.95, ARI=0.5889, time=0.10s
HS (best): WCSS=3416.30, ARI=0.5326, time=4.50s
```

- ✅ HS tem WCSS ligeiramente menor (~1% melhor)
- ⚠️  HS tem ARI ligeiramente menor (0.53 vs 0.59)
- ❌ HS é ~45x mais lento por execução
- **Conclusão**: trade-off clássico — melhor WCSS mas menos concordância com labels verdadeiros

## Customizar e expandir

### Rodar com diferentes parâmetros

Edite o arquivo `benchmark_hs.py` (linhas 50-57) para ajustar o grid:

```python
# Aumentar varredura de parâmetros
grid = []
for hms in [10, 20, 30, 40]:           # mais valores
    for par in [0.1, 0.2, 0.3, 0.4]:   # mais valores
        for bw in [0.01, 0.05, 0.1]:   # mais valores
            for max_iter in [100, 200, 500]:  # variar iterações
                grid.append({'hms': hms, 'hmcr': 0.95, 'par': par, 'bw': bw, 'max_iter': max_iter})
```

Depois rode novamente:
```bash
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/python relatorio_hs/benchmark_hs.py
```

### Rodar múltiplas seeds (estatística robusta)

Edite `benchmark_hs.py` para adicionar loop de seeds (após linha 30):

```python
all_results = []
for seed in [1, 2, 3, 5, 42, 123]:
    print(f'\n=== Seed {seed} ===')
    # [resto do código do benchmark aqui]
    # adicionar 'seed': seed ao dicionário de resultados
    all_results.extend(results)

df_all = pd.DataFrame(all_results)
df_all.to_csv(os.path.join(OUT_DIR, 'hs_benchmark_results_all_seeds.csv'), index=False)
```

### Usar em código próprio

```python
from relatorio_hs.harmony_search import HarmonySearchClustering
import numpy as np

# carregar seus dados
X = np.loadtxt('seu_dataset.csv', delimiter=',')

# criar e rodar HS
hs = HarmonySearchClustering(
    hms=30,           # tamanho memória
    hmcr=0.95,        # taxa memória
    par=0.3,          # taxa pitch adjustment
    bw=0.02,          # banda pitch
    max_iter=500,     # número improvisações
    refine=True,      # refinar com K-Means
    n_refine=5,       # iterações K-Means por improviso
    random_state=42   # reprodutibilidade
)

centroids, labels = hs.fit(X, k=10, init='kmeans++', verbose=True)
wcss = hs.best_score_

print(f"WCSS encontrado: {wcss}")
print(f"Labels: {labels}")
```

## Incluir no relatório LaTeX

### Código exemplo para `Trabalho/Testes.tex`

```latex
\section{Testes e Resultados}

\subsection{Configuração Experimental}
Os testes foram realizados no dataset \textit{pendigits}, contendo 7494 amostras com 16 características cada,
divididas em 10 classes (dígitos 0-9). O objetivo foi minimizar a função WCSS e comparar o desempenho do 
Harmony Search com o baseline K-Means (sklearn).

\subsection{Métricas}
Utilizamos as seguintes métricas:
\begin{itemize}
    \item \textbf{WCSS} (Within-Cluster Sum of Squares): medida direta da compactação de clusters.
    \item \textbf{ARI} (Adjusted Rand Index): concordância com os rótulos verdadeiros.
    \item \textbf{Tempo de execução}: segundos decorridos por execução.
\end{itemize}

\subsection{Resultados}
\begin{table}[ht]
    \centering
    \begin{tabular}{|l|r|r|r|}
        \hline
        \textbf{Algoritmo} & \textbf{WCSS} & \textbf{ARI} & \textbf{Tempo (s)} \\
        \hline
        K-Means (sklearn) & 3451.95 & 0.5889 & 0.10 \\
        \hline
        Harmony Search & 3416.30 & 0.5326 & 4.50 \\
        \hline
    \end{tabular}
    \caption{Comparação entre Harmony Search e K-Means no dataset pendigits.}
    \label{tab:hs_vs_kmeans}
\end{table}

\begin{figure}[ht]
    \centering
    \includegraphics[width=0.45\textwidth]{relatorio_hs/report_data/plots/wcss_vs_configs.png}
    \includegraphics[width=0.45\textwidth]{relatorio_hs/report_data/plots/ari_vs_configs.png}
    \caption{Desempenho de diferentes configurações do Harmony Search.}
    \label{fig:hs_configs}
\end{figure}

\subsection{Análise}
O Harmony Search obteve um WCSS ligeiramente menor (1\% melhor), indicando uma partição levemente mais 
compacta segundo a métrica euclidiana. Entretanto, em termos de concordância com os rótulos verdadeiros 
(ARI), o K-Means mostrou desempenho superior. Isso sugere que a minimização de WCSS não captura totalmente 
a estrutura de classes do dataset pendigits.
```

## Troubleshooting

### Erro: "ModuleNotFoundError: No module named 'harmony_search'"

Certifique-se de que está no diretório correto:
```bash
cd /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho
```

Ou rode com o caminho absoluto:
```bash
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/python /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/relatorio_hs/benchmark_hs.py
```

### Erro: "FileNotFoundError: data/pendigits.tra"

Verifique se o arquivo existe:
```bash
ls -la /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/data/pendigits.tra
```

### Erro de importação de sklearn, matplotlib, pandas

Use o Python do ambiente virtual (que já tem tudo instalado):
```bash
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/python relatorio_hs/benchmark_hs.py
```

Se precisar reinstalar:
```bash
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/pip install --upgrade scikit-learn matplotlib pandas
```

## Resumo de comandos úteis

```bash
# Entrar no diretório
cd /home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho

# Teste rápido (sintético)
python3 relatorio_hs/run_hs.py

# Teste no dataset real
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/python relatorio_hs/run_hs_pendigits.py

# Benchmark completo (gera resultados para relatório)
/home/adriel/Documents/Faculdade/2025.2/PAA/Trabalho/.venv/bin/python relatorio_hs/benchmark_hs.py

# Ver resultados
cat relatorio_hs/report_data/summary_for_report.csv
cat relatorio_hs/report_data/hs_benchmark_results.csv

# Abrir plots
xdg-open relatorio_hs/report_data/plots/wcss_vs_configs.png
xdg-open relatorio_hs/report_data/plots/ari_vs_configs.png
```

## Próximos passos

1. ✅ Execute o benchmark (`benchmark_hs.py`) para gerar dados completos.
2. ✅ Abra os gráficos e verifique se fazem sentido.
3. ✅ Copie os CSVs/JSONs para o seu relatório LaTeX.
4. ⚠️  (Opcional) Rode com mais seeds e mais configurações para estatística mais robusta.
5. ⚠️  (Opcional) Gere visualizações PCA 2D coloridas com clusters.
6. ✅ Adicione a seção "Testes e Resultados" ao relatório usando template acima.

Dúvidas? Consulte este arquivo ou veja o `README.md` na pasta `relatorio_hs`.
