"""Genera figuras individuales (hist+PDF global, hist+PDF zoom y Q-Q) para:
 - Intervalos entre llegadas (inter_arrival_seconds)
 - Fee rate (fee_rate_sats_per_byte)
 - Tamaños de transacción (size_bytes) - modelo único
Escenarios: baja y alta congestión (dos CSV distintos con mismo esquema temporal).

Asume:
 - Se dispone de timestamps en 'timestamp_utc' para derivar inter_arrival_seconds
 - Columnas: fee_rate_sats_per_byte, size_bytes

Salida (por escenario low/high):
  interarrivals_low.png / interarrivals_low_zoom.png / interarrivals_low_qq.png
  interarrivals_high.png / interarrivals_high_zoom.png / interarrivals_high_qq.png
  feerate_low.png / feerate_low_zoom.png / feerate_low_qq.png
  feerate_high.png / feerate_high_zoom.png / feerate_high_qq.png
  size_single_low.png / size_single_low_zoom.png / size_single_low_qq.png
  size_single_high.png / size_single_high_zoom.png / size_single_high_qq.png

Distribuciones:
 - Intervalos: Inverse Gamma (invgamma)
 - Fee rate low: Johnson SU (johnsonsu)
 - Fee rate high: Log-Normal (lognorm) (según texto actual; ajustar a johnsonsu si se actualiza)
 - Tamaños: Johnson SU (johnsonsu) - modelo único para ambos escenarios

Para máxima velocidad, no se hace validación cruzada aquí: solo fit directo.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

SCENARIOS = [
    {
        'name': 'low',
        'csv': 'Toma de Datos/mempool_data_final_20250919_054047.csv',
        'fee_dist': 'johnsonsu'
    },
    {
        'name': 'high',
        'csv': 'Toma de Datos/mempool_data_final_20250922_110158.csv',
        'fee_dist': 'lognorm'  # cambiar a johnsonsu si actualizas el paper luego
    }
]

"""Ajuste: todas las figuras pasan a ser CUADRADAS para uniformidad visual con el Q-Q mixto.

Se define un tamaño cuadrado único FIG_SIZE_SQ utilizado en:
 - Histogramas globales
 - Histogramas con zoom
 - Q-Q plots

Si se necesita ajustar el tamaño global, modificar FIG_SIZE_SQ.
"""

# Parámetros visuales
BINS_MAIN = 120
BINS_ZOOM = 100
ZOOM_MAX_INTER = 3.0   # segundos (ajustable)
ZOOM_MAX_FEE = 400     # fee rate recortado para zoom (ajustar según rango real)
ZOOM_MAX_SIZE = 1200   # bytes para zoom de tamaños
ALPHA_HIST = 0.55
FIG_SIZE_SQ = (6.2, 6.2)  # Tamaño cuadrado consistente

# Probabilidades para Q-Q
QQ_PROBS = np.linspace(0.01, 0.99, 110)


def _fit(dist_name, data):
    dist = getattr(stats, dist_name)
    params = dist.fit(data)
    return dist, params


def _qq_plot(data, dist, params, title, outfile):
    probs = QQ_PROBS
    theo = dist.ppf(probs, *params)
    emp = np.quantile(data, probs)
    plt.figure(figsize=FIG_SIZE_SQ)
    plt.scatter(theo, emp, s=18, alpha=0.65, label='Datos')
    mn = min(theo.min(), emp.min())
    mx = max(theo.max(), emp.max())
    plt.plot([mn, mx], [mn, mx], 'k--', lw=1.2)
    plt.title(title)
    plt.xlabel('Cuantiles Teóricos')
    plt.ylabel('Cuantiles Empíricos')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=170)
    plt.close()
    print(f"  ✅ Guardado {outfile}")


def _hist_plots(data, dist, params, variable_label, prefix, zoom_max):
    # Global
    x = np.linspace(data.min(), np.quantile(data, 0.995), 1000)
    pdf = dist.pdf(x, *params)
    plt.figure(figsize=FIG_SIZE_SQ)
    plt.hist(data, bins=BINS_MAIN, density=True, alpha=ALPHA_HIST, color='#A9CCE3', edgecolor='black', label='Datos')
    plt.plot(x, pdf, 'r-', lw=2, label=f'Ajuste {dist.name}')
    plt.title(f'{variable_label} - vista global')
    plt.xlabel(variable_label)
    plt.ylabel('Densidad')
    plt.legend(frameon=False, fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out1 = f"{prefix}.png"
    plt.savefig(out1, dpi=170)
    plt.close()
    print(f"  ✅ Guardado {out1}")

    # Zoom
    data_zoom = data[data <= zoom_max]
    xz = np.linspace(data.min(), min(zoom_max, np.quantile(data_zoom, 0.995) if len(data_zoom)>10 else zoom_max), 1000)
    pdf_z = dist.pdf(xz, *params)
    plt.figure(figsize=FIG_SIZE_SQ)
    plt.hist(data_zoom, bins=BINS_ZOOM, density=True, alpha=ALPHA_HIST, color='#A9CCE3', edgecolor='black', label=f'Datos <= {zoom_max}')
    plt.plot(xz, pdf_z, 'r-', lw=2, label=f'Ajuste {dist.name}')
    plt.title(f'{variable_label} - zoom <= {zoom_max}')
    plt.xlabel(variable_label)
    plt.ylabel('Densidad')
    plt.legend(frameon=False, fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out2 = f"{prefix}_zoom.png"
    plt.savefig(out2, dpi=170)
    plt.close()
    print(f"  ✅ Guardado {out2}")


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    for sc in SCENARIOS:
        csv_path = os.path.join(base, sc['csv'])
        if not os.path.isfile(csv_path):
            print(f"[ERROR] Falta {csv_path}, omitiendo {sc['name']}")
            continue
        print(f"\n=== Escenario {sc['name']} ===")
        df = pd.read_csv(csv_path)
        # Orden temporal y derivar inter-arrival
        if 'timestamp_utc' in df.columns:
            df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
            df = df.sort_values('timestamp_utc')
            df['inter_arrival_seconds'] = df['timestamp_utc'].diff().dt.total_seconds()
        else:
            print('[WARN] No timestamp_utc: no se pueden derivar intervalos')
            continue
        # Limpieza
        inter = df['inter_arrival_seconds'].values
        inter = inter[np.isfinite(inter) & (inter > 0)]
        fee = df['fee_rate_sats_per_byte'].values if 'fee_rate_sats_per_byte' in df.columns else None
        if fee is None:
            print('[WARN] Sin columna fee_rate_sats_per_byte')
            continue
        fee = fee[np.isfinite(fee) & (fee > 0)]
        
        # Agregar procesamiento de tamaños
        size = df['size_bytes'].values if 'size_bytes' in df.columns else None
        if size is None:
            print('[WARN] Sin columna size_bytes')
        else:
            size = size[np.isfinite(size) & (size > 0)]

        # Ajustes
        dist_inter, p_inter = _fit('invgamma', inter)
        dist_fee, p_fee = _fit(sc['fee_dist'], fee)
        if size is not None:
            dist_size, p_size = _fit('johnsonsu', size)

        # Plots inter-arrival
        _hist_plots(inter, dist_inter, p_inter, 'Intervalos (s)', f'interarrivals_{sc["name"]}', ZOOM_MAX_INTER)
        _qq_plot(inter, dist_inter, p_inter, f'Q-Q Intervalos ({sc["name"]})', f'interarrivals_{sc["name"]}_qq.png')

        # Plots fee rate
        _hist_plots(fee, dist_fee, p_fee, 'Fee rate (sats/vB)', f'feerate_{sc["name"]}', ZOOM_MAX_FEE)
        _qq_plot(fee, dist_fee, p_fee, f'Q-Q Fee rate ({sc["name"]})', f'feerate_{sc["name"]}_qq.png')

        # Plots tamaños (modelo único)
        if size is not None:
            _hist_plots(size, dist_size, p_size, 'Tamaño (bytes)', f'size_single_{sc["name"]}', ZOOM_MAX_SIZE)
            _qq_plot(size, dist_size, p_size, f'Q-Q Tamaños modelo único ({sc["name"]})', f'size_single_{sc["name"]}_qq.png')

        print(f"Parámetros intervalos {sc['name']}: {tuple(round(x,5) for x in p_inter)}")
        print(f"Parámetros fee rate {sc['name']}: {tuple(round(x,5) for x in p_fee)}")
        if size is not None:
            print(f"Parámetros tamaños {sc['name']}: {tuple(round(x,5) for x in p_size)}")

if __name__ == '__main__':
    main()
