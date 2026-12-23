"""Script rápido y hardcodeado para generar únicamente el Q-Q exacto
de la mezcla segmentada de tamaños de transacción (size_bytes).

Objetivo: minimizar tiempo de ejecución. Solo:
 1. Carga CSV
 2. Segmenta por cutoff conocido
 3. Ajusta distribuciones específicas (hardcode)
 4. Calcula cuantiles teóricos de la mezcla por inversión numérica
 5. Genera y guarda la figura Q-Q Exacto

Para cambiar entre escenarios:
 - Alta congestión (ejemplo): small = johnsonsu, large = pareto
 - Baja congestión: small = johnsonsu, large = johnsonsu

Modificar abajo las constantes según necesidad.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ===================== CONFIGURACIÓN RÁPIDA =====================
# Archivo CSV (ajustar a low/high según corresponda)
CSV_FILE = 'Toma de Datos/mempool_data_final_20250919_054047.csv'   # Baja congestión

VAR_COLUMN = 'size_bytes'
CUTOFF = 300

# Definición de distribuciones por segmento
# Escenario baja congestión: ambos segmentos modelados con Johnson SU
DIST_SMALL = 'johnsonsu'
DIST_LARGE = 'johnsonsu'

# Nombre de archivo de salida (se auto-anota escenario)
OUTPUT_FIG = f"qq_exacto_segmentado_size_{'high' if DIST_LARGE=='pareto' else 'low'}.png"
N_POINTS = 140          # puntos en Q-Q
P_MIN, P_MAX = 0.01, 0.99
MAX_ITERS_BINSEARCH = 55
TOL = 1e-8

# Tamaño de figura uniforme
FIG_SIZE_SQ = (6.2, 6.2)  # Mismo tamaño que todos los otros scripts


def fit_distribution(data: np.ndarray, dist_name: str):
    dist = getattr(stats, dist_name)
    params = dist.fit(data)
    return dist, params


def mixture_cdf(x, w_s, dist_s, ps, dist_l, pl):
    return w_s * dist_s.cdf(x, *ps) + (1 - w_s) * dist_l.cdf(x, *pl)


def mixture_ppf(p, w_s, dist_s, ps, dist_l, pl, lo, hi):
    # Búsqueda binaria numérica para F_mix(x)=p
    for _ in range(MAX_ITERS_BINSEARCH):
        mid = 0.5 * (lo + hi)
        Fm = mixture_cdf(mid, w_s, dist_s, ps, dist_l, pl)
        if abs(Fm - p) < TOL:
            return mid
        if Fm < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_FILE)
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No se encontró el CSV: {ruta}")
    df = pd.read_csv(ruta)
    if VAR_COLUMN not in df.columns:
        raise ValueError(f"Columna {VAR_COLUMN} no está en el dataset")

    data = df[VAR_COLUMN].values
    data = data[np.isfinite(data) & (data > 0)]
    data.sort()
    seg_small = data[data < CUTOFF]
    seg_large = data[data >= CUTOFF]
    if len(seg_small) == 0 or len(seg_large) == 0:
        raise ValueError("Segmentos vacíos: revisar cutoff o datos")

    w_small = len(seg_small) / len(data)
    w_large = 1 - w_small

    dist_s, ps = fit_distribution(seg_small, DIST_SMALL)
    dist_l, pl = fit_distribution(seg_large, DIST_LARGE)

    # Rango de búsqueda para cuantiles de la mezcla
    lo = min(seg_small.min(), seg_large.min())
    hi = np.quantile(data, 0.9995)

    probs = np.linspace(P_MIN, P_MAX, N_POINTS)
    theo_vals = np.array([
        mixture_ppf(p, w_small, dist_s, ps, dist_l, pl, lo, hi)
        for p in probs
    ])
    emp_vals = np.quantile(data, probs)

    # Figura
    plt.figure(figsize=FIG_SIZE_SQ)
    plt.scatter(theo_vals, emp_vals, s=18, alpha=0.65, label='Datos vs Mezcla')
    mn = min(theo_vals.min(), emp_vals.min())
    mx = max(theo_vals.max(), emp_vals.max())
    plt.plot([mn, mx], [mn, mx], 'k--', lw=1.2, label='Identidad')
    plt.title(f"Q-Q Exacto Mezcla size_bytes (cutoff={CUTOFF})")
    plt.xlabel('Cuantiles Teóricos Mezcla')
    plt.ylabel('Cuantiles Empíricos')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=160)
    print(f"✅ Figura guardada: {OUTPUT_FIG}")
    # Opcional mostrar
    # plt.show()

    # Log breve
    print("--- RESUMEN ---")
    print(f"Archivo: {CSV_FILE}")
    print(f"Segmento pequeño: n={len(seg_small)} ({w_small:.2%}) Dist={DIST_SMALL} params={tuple(round(p,5) for p in ps)}")
    print(f"Segmento grande:  n={len(seg_large)} ({w_large:.2%}) Dist={DIST_LARGE} params={tuple(round(p,5) for p in pl)}")


if __name__ == '__main__':
    main()
