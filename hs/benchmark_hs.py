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
    data = np.loadtxt(path, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1].astype(int)
    return X, y


def wcss_from_centroids(centroids, X):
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
