import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.model_selection import KFold
import warnings
import os

warnings.filterwarnings("ignore")

class DistributionFitter:
    """Versión reutilizada para ajuste robusto de distribuciones (copiada)."""
    def __init__(self, distributions_for_times=None, distributions_for_values=None):
        self.distributions_for_times = distributions_for_times or [
            'expon', 'gamma', 'weibull_min', 'lognorm', 'invgamma', 'rayleigh'
        ]
        self.distributions_for_values = distributions_for_values or [
            'lognorm', 'gamma', 'weibull_min', 'pareto', 'burr', 'chi2', 'beta',
            'genpareto', 'johnsonsu', 't'
        ]
        self.ks_thresholds = {
            'excellent': 0.05,
            'very_good': 0.10,
            'good': 0.20,
            'acceptable': 0.30
        }
        self.overfitting_thresholds = {
            'bic_suspicious': -8000,
            'ks_too_low': 0.02,
            'param_instability': 0.3
        }

    def analyze_data_characteristics(self, data, variable_name):
        clean_data = data[data > 0].dropna()
        skewness = stats.skew(clean_data)
        kurtosis = stats.kurtosis(clean_data)
        Q1, Q3 = clean_data.quantile([0.25, 0.75])
        IQR = Q3 - Q1
        outliers_extreme = ((clean_data > Q3 + 3*IQR) | (clean_data < Q1 - 3*IQR)).sum()
        percentiles = clean_data.quantile([0.90, 0.95, 0.99])
        tail_ratio = percentiles[0.99] / percentiles[0.95]
        return {
            'skewness': skewness,
            'kurtosis': kurtosis,
            'sample_size': len(clean_data),
            'high_skewness': abs(skewness) > 2,
            'high_kurtosis': kurtosis > 7,
            'heavy_tails': tail_ratio > 2.5,
            'is_time_series': 'tiempo' in variable_name.lower() or 'arrival' in variable_name.lower(),
            'many_outliers': outliers_extreme > len(clean_data) * 0.01
        }

    def cross_validation_ks(self, data, distribution_name, n_splits=5):
        clean_data = data[data > 0].dropna()
        if len(clean_data) < 50:
            n_splits = min(3, len(clean_data)//10)
        if n_splits < 2:
            return {'cv_ks_mean': np.inf, 'cv_ks_std': np.inf, 'cv_successful': False}
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        ks_scores = []
        try:
            dist = getattr(stats, distribution_name)
            for train_idx, val_idx in kf.split(clean_data):
                train_data = clean_data.iloc[train_idx]
                val_data = clean_data.iloc[val_idx]
                params = dist.fit(train_data)
                ks_stat, _ = stats.kstest(val_data, lambda x: dist.cdf(x, *params))
                ks_scores.append(ks_stat)
            return {'cv_ks_mean': np.mean(ks_scores), 'cv_ks_std': np.std(ks_scores), 'cv_successful': True, 'n_splits_used': n_splits}
        except Exception:
            return {'cv_ks_mean': np.inf, 'cv_ks_std': np.inf, 'cv_successful': False}

    def bootstrap_parameter_stability(self, data, distribution_name, n_bootstrap=20):
        clean_data = data[data > 0].dropna()
        try:
            dist = getattr(stats, distribution_name)
            bootstrap_params = []
            for _ in range(n_bootstrap):
                sample = np.random.choice(clean_data, size=len(clean_data), replace=True)
                params = dist.fit(sample)
                bootstrap_params.append(params)
            if len(bootstrap_params) > 5:
                param_matrix = np.array(bootstrap_params)
                cv_scores = []
                for i in range(param_matrix.shape[1]):
                    pm = np.mean(param_matrix[:, i])
                    ps = np.std(param_matrix[:, i])
                    cv_scores.append(ps / (abs(pm) + 1e-10))
                return np.mean(cv_scores)
        except Exception:
            pass
        return np.inf

    def fit_single_distribution(self, data, distribution_name):
        clean_data = data[data > 0].dropna()
        try:
            dist = getattr(stats, distribution_name)
            params = dist.fit(clean_data)
            n_params = len(params)
            n_obs = len(clean_data)
            log_likelihood = np.sum(dist.logpdf(clean_data, *params))
            aic = -2 * log_likelihood + 2 * n_params
            bic = -2 * log_likelihood + n_params * np.log(n_obs)
            hqic = -2 * log_likelihood + 2 * n_params * np.log(np.log(n_obs))
            ks_stat, p_value = stats.kstest(clean_data, lambda x: dist.cdf(x, *params))
            cv_metrics = self.cross_validation_ks(data, distribution_name)
            param_stability = self.bootstrap_parameter_stability(data, distribution_name)
            overfitting_flags = {
                'suspicious_bic': bic < self.overfitting_thresholds['bic_suspicious'],
                'ks_too_low': cv_metrics['cv_ks_mean'] < self.overfitting_thresholds['ks_too_low'],
                'unstable_params': param_stability > self.overfitting_thresholds['param_instability'],
                'impossible_likelihood': log_likelihood > 0
            }
            overfitting_score = sum(overfitting_flags.values())
            return {
                'distribution': distribution_name,
                'params': params,
                'n_params': n_params,
                'log_likelihood': log_likelihood,
                'aic': aic,
                'bic': bic,
                'hqic': hqic,
                'ks_stat': ks_stat,
                'p_value': p_value,
                'cv_ks_mean': cv_metrics['cv_ks_mean'],
                'cv_ks_std': cv_metrics['cv_ks_std'],
                'param_stability': param_stability,
                'overfitting_score': overfitting_score,
                'overfitting_flags': overfitting_flags,
                'fit_successful': True
            }
        except Exception as e:
            return {'distribution': distribution_name,'params': None,'fit_successful': False,'error': str(e),'aic': np.inf,'bic': np.inf,'cv_ks_mean': np.inf,'overfitting_score': 10}

    def intelligent_selection(self, results, characteristics, variable_name):
        valid_results = [r for r in results if r['fit_successful']]
        if not valid_results:
            raise ValueError("Ninguna distribución se ajustó exitosamente")
        if characteristics['is_time_series']:
            preference_bonuses = {
                'expon': -100 if not characteristics['high_skewness'] else 200,
                'gamma': -300,
                'weibull_min': -200,
                'lognorm': -400 if characteristics['high_skewness'] else 100,
                'invgamma': -250,
                'rayleigh': -150
            }
        else:
            preference_bonuses = {
                'lognorm': -500,
                'gamma': -200,
                'weibull_min': -100,
                'pareto': -700 if characteristics['heavy_tails'] else 300,
                'burr': -500 if characteristics['high_kurtosis'] else 150,
                'chi2': -50,
                'beta': 150,
                'genpareto': -650 if characteristics['heavy_tails'] else 250,
                'johnsonsu': -600 if (characteristics['high_skewness'] or characteristics['high_kurtosis']) else 200,
                't': -400 if characteristics['heavy_tails'] else 100
            }
        scored_results = []
        for result in valid_results:
            base_bic = result['bic']
            cv_ks = result['cv_ks_mean']
            overfitting = result['overfitting_score']
            bonus = preference_bonuses.get(result['distribution'], 0)
            if cv_ks > 0.4:
                penalty = 2000
            elif cv_ks > 0.25:
                penalty = 500
            else:
                penalty = 0
            overfitting_penalty = overfitting * 300
            adjusted_score = base_bic + bonus + penalty + overfitting_penalty
            scored_results.append({**result,'adjusted_bic': adjusted_score,'preference_bonus': bonus,'quality_penalty': penalty,'overfitting_penalty': overfitting_penalty})
        scored_results.sort(key=lambda x: x['adjusted_bic'])
        best_candidate = scored_results[0]
        if best_candidate['overfitting_score'] >= 3 and len(scored_results) > 1:
            best_candidate = scored_results[1]
            best_candidate['fallback_applied'] = True
        else:
            best_candidate['fallback_applied'] = False
        return best_candidate, scored_results

    def classify_fit_quality(self, cv_ks_mean):
        if cv_ks_mean < self.ks_thresholds['excellent']:
            return "Excelente"
        elif cv_ks_mean < self.ks_thresholds['very_good']:
            return "Muy bueno"
        elif cv_ks_mean < self.ks_thresholds['good']:
            return "Bueno"
        elif cv_ks_mean < self.ks_thresholds['acceptable']:
            return "Aceptable"
        else:
            return "Inaceptable"

    def fit_variable(self, data, variable_name):
        characteristics = self.analyze_data_characteristics(data, variable_name)
        candidates = self.distributions_for_times if characteristics['is_time_series'] else self.distributions_for_values
        results = [self.fit_single_distribution(data, d) for d in candidates]
        best_dist, all_results = self.intelligent_selection(results, characteristics, variable_name)
        quality = self.classify_fit_quality(best_dist['cv_ks_mean'])
        return {'variable_name': variable_name,'characteristics': characteristics,'best_distribution': best_dist,'all_results': all_results,'fit_quality': quality}

    def create_diagnostic_plot(self, data, best_result, variable_name):
        """Genera 4 gráficos: Hist+PDF, Q-Q, Residuos, CDF comparativa."""
        clean_data = data[data > 0].dropna().astype(float)
        if clean_data.empty:
            print(f"[Aviso] Sin datos positivos para {variable_name}.")
            return
        dist_name = best_result.get('distribution') if best_result else None
        params = best_result.get('params') if best_result else None
        if (dist_name is None) or (params is None):
            print(f"[Aviso] Ajuste incompleto para {variable_name}; se omiten gráficos.")
            return
        try:
            dist = getattr(stats, dist_name)
        except AttributeError:
            print(f"[Aviso] Distribución {dist_name} no encontrada.")
            return
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        (ax1, ax2), (ax3, ax4) = axes
        plt.suptitle(f"Diagnóstico: {variable_name} ({dist_name.upper()})", fontsize=15, fontweight='bold')
        # 1 Hist + PDF
        try:
            lower_x = clean_data.min()
            upper_x = clean_data.quantile(0.995)
            if not np.isfinite(upper_x) or upper_x <= lower_x:
                upper_x = clean_data.max()
            ax1.hist(clean_data, bins=100, density=True, alpha=0.65, color='#5DADE2', label='Datos')
            x_range = np.linspace(lower_x, upper_x, 800)
            y_pdf = dist.pdf(x_range, *params)
            ax1.plot(x_range, y_pdf, 'r-', lw=2, label=f'{dist_name.upper()} PDF')
            ax1.set_title('Histograma y PDF')
            ax1.legend()
            ax1.grid(alpha=0.3)
        except Exception as e:
            ax1.text(0.05,0.9,f'Error PDF: {e}', transform=ax1.transAxes, fontsize=8, color='red')
        # 2 Q-Q
        sorted_data = np.sort(clean_data.values)
        probs = (np.arange(1, len(sorted_data)+1) - 0.5) / len(sorted_data)
        try:
            theo_quants = dist.ppf(probs, *params)
        except Exception:
            theo_quants = np.full_like(sorted_data, np.nan)
        ax2.scatter(theo_quants, sorted_data, s=10, alpha=0.5, color='purple')
        finite_mask = np.isfinite(theo_quants) & np.isfinite(sorted_data)
        if finite_mask.any():
            min_q = np.nanmin(np.concatenate([theo_quants[finite_mask], sorted_data[finite_mask]]))
            max_q = np.nanmax(np.concatenate([theo_quants[finite_mask], sorted_data[finite_mask]]))
            ax2.plot([min_q, max_q], [min_q, max_q], 'r--', lw=1)
        ax2.set_title('Q-Q Plot')
        ax2.set_xlabel('Teórico')
        ax2.set_ylabel('Empírico')
        ax2.grid(alpha=0.3)
        # 3 Residuos cuantiles
        if finite_mask.any():
            resid = sorted_data[finite_mask] - theo_quants[finite_mask]
            ax3.plot(probs[finite_mask], resid, '.', color='green', alpha=0.55, markersize=4)
            ax3.axhline(0, color='black', lw=1)
            ax3.set_title('Residuos de Cuantiles (Emp - Teo)')
            ax3.set_xlabel('Probabilidad acumulada')
            ax3.set_ylabel('Residuo')
            ax3.grid(alpha=0.3)
        else:
            ax3.text(0.1,0.5,'No residuos', transform=ax3.transAxes)
        # 4 CDF
        empirical_cdf = np.arange(1, len(sorted_data)+1) / len(sorted_data)
        try:
            theoretical_cdf = dist.cdf(sorted_data, *params)
        except Exception:
            theoretical_cdf = np.full_like(sorted_data, np.nan)
        ax4.plot(sorted_data, empirical_cdf, 'b-', lw=1.8, label='Empírica')
        ax4.plot(sorted_data, theoretical_cdf, 'r--', lw=1.5, label='Teórica')
        ax4.set_title('CDF Comparativa')
        ax4.legend()
        ax4.grid(alpha=0.3)
        plt.tight_layout(rect=[0,0.03,1,0.95])
        plt.show()
# ======================= NUEVAS FUNCIONES PARA SEGMENTACIÓN ====================

def fit_segmented_variable(data: pd.Series, variable_name: str, cutoff_point: float, fitter: DistributionFitter, n_bootstrap: int = 15):
    """Divide los datos en dos segmentos y ajusta cada uno por separado.
    Añade cálculo explícito de estabilidad de parámetros (bootstrap) guardado en cada segmento.
    """
    clean_data = data[data > 0].dropna()
    seg_small = clean_data[clean_data < cutoff_point]
    seg_large = clean_data[clean_data >= cutoff_point]
    n_total = len(clean_data)
    w_small = len(seg_small) / n_total if n_total > 0 else 0
    w_large = len(seg_large) / n_total if n_total > 0 else 0

    print(f"\n--- SEGMENTACIÓN {variable_name} ---")
    print(f"Cutoff: {cutoff_point} bytes")
    print(f"Segmento Pequeño (< {cutoff_point}): {len(seg_small)} obs ({w_small:.2%})")
    print(f"Segmento Grande (≥ {cutoff_point}): {len(seg_large)} obs ({w_large:.2%})")

    result_small = fitter.fit_variable(seg_small, f"{variable_name} - Pequeño") if len(seg_small) > 20 else None
    result_large = fitter.fit_variable(seg_large, f"{variable_name} - Grande") if len(seg_large) > 20 else None

    # Cálculo explícito de estabilidad (puede diferir del interno si se quiere otro n_bootstrap)
    if result_small and result_small['best_distribution'].get('best_distribution') if False else True:
        if result_small:
            bd = result_small['best_distribution']
            bd['explicit_param_stability'] = fitter.bootstrap_parameter_stability(seg_small, bd['distribution'], n_bootstrap=n_bootstrap)
    if result_large and result_large['best_distribution'].get('best_distribution') if False else True:
        if result_large:
            bd = result_large['best_distribution']
            bd['explicit_param_stability'] = fitter.bootstrap_parameter_stability(seg_large, bd['distribution'], n_bootstrap=n_bootstrap)

    return {
        'variable_name': variable_name,
        'cutoff': cutoff_point,
        'weights': {'small': w_small, 'large': w_large},
        'segments': {
            'small': {'data': seg_small, 'fit': result_small},
            'large': {'data': seg_large, 'fit': result_large}
        }
    }

def plot_segmented_fit(full_data: pd.Series, segmented_results: dict):
    """Grafica histograma completo + PDFs ponderadas + mezcla combinada."""
    clean_data = full_data[full_data > 0].dropna()
    weights = segmented_results['weights']
    seg_info = segmented_results['segments']
    cutoff = segmented_results['cutoff']

    x = np.linspace(clean_data.min(), clean_data.quantile(0.995), 800)

    plt.figure(figsize=(12, 7))
    plt.hist(clean_data, bins=120, density=True, alpha=0.55, color='#AED6F1', label='Datos Empíricos')

    total_pdf = np.zeros_like(x)

    for key, label, color in [('small','Pequeño','#27AE60'), ('large','Grande','#CB4335')]:
        segment = seg_info[key]
        fit = segment['fit']
        if fit and fit['best_distribution']['best_distribution'] if False else True:  # placeholder logical simplification
            if fit and fit['best_distribution']:
                dist_name = fit['best_distribution']['distribution']
                params = fit['best_distribution']['params']
                if params is None:
                    continue
                try:
                    dist = getattr(stats, dist_name)
                    pdf_vals = dist.pdf(x, *params)
                    weighted_pdf = pdf_vals * weights[key]
                    total_pdf += weighted_pdf
                    plt.plot(x, weighted_pdf, '-', lw=2, color=color, label=f"{dist_name} ({label}) * peso")
                except Exception as e:
                    print(f"Error generando PDF {dist_name} segmento {key}: {e}")

    plt.plot(x, total_pdf, 'k--', lw=2.2, label='Mezcla Ponderada')
    plt.axvline(cutoff, color='black', lw=1.5, linestyle=':', label=f'Cutoff {cutoff}')
    plt.title(f"Modelo Segmentado: {segmented_results['variable_name']}")
    plt.xlabel('Valor')
    plt.ylabel('Densidad')
    plt.legend()
    plt.grid(alpha=0.3)
    # Verificación numérica aproximada (solo informativa)
    approx_integral = np.trapz(total_pdf, x)
    print(f"Integral aproximada de mezcla (rango recortado 0-99.5%): {approx_integral:.4f}")
    plt.tight_layout()
    plt.show()


def generate_from_segmented_model(segmented_model: dict, size: int = 1, random_state: int | None = None):
    """Genera nuevas muestras a partir del modelo segmentado (mezcla discreta de dos componentes)."""
    if random_state is not None:
        np.random.seed(random_state)
    weights = segmented_model['weights']
    seg_info = segmented_model['segments']
    samples = []
    keys = ['small', 'large']
    probs = [weights['small'], weights['large']]
    if sum(probs) == 0:
        return np.array([])
    probs = np.array(probs) / sum(probs)
    chosen = np.random.choice(keys, size=size, p=probs)
    for k in chosen:
        fit = seg_info[k]['fit']
        if not fit:
            samples.append(np.nan)
            continue
        dist_name = fit['best_distribution']['distribution']
        params = fit['best_distribution']['params']
        if params is None:
            samples.append(np.nan)
            continue
        try:
            dist = getattr(stats, dist_name)
            # Generación: interpretar parámetros (shape(s), loc, scale)
            # SciPy: rvs(*params, size=1)
            val = dist.rvs(*params, size=1)[0]
            samples.append(val)
        except Exception:
            samples.append(np.nan)
    return np.array(samples)

# =============================== MAIN ==========================================

def main():
    ARCHIVO_CSV = "mempool_data_final_20250922_110158.csv"
    VARIABLES_STANDARD = [
        ('inter_arrival_seconds', "Tiempos entre Llegadas (s)"),
        ('fee_rate_sats_per_byte', "Tasas de Comisión (sats/byte)")
    ]
    SIZE_VARIABLE = ('size_bytes', "Tamaños de Transacción (bytes)")
    CUTOFF_BYTES = 500

    try:
        print("🚀 ANÁLISIS DE DISTRIBUCIONES CON SEGMENTACIÓN")
        print("="*65)
        ruta_archivo = os.path.join(os.path.dirname(os.path.abspath(__file__)), ARCHIVO_CSV)
        df = pd.read_csv(ruta_archivo)
        print(f"✅ Datos cargados: {len(df):,} filas")
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
        df = df.sort_values(by='timestamp_utc')
        df['inter_arrival_seconds'] = df['timestamp_utc'].diff().dt.total_seconds()

        fitter = DistributionFitter()

        # Análisis estándar
        standard_results = []
        for col, name in VARIABLES_STANDARD:
            res = fitter.fit_variable(df[col], name)
            standard_results.append(res)

        # Segmentación size_bytes
        size_res = fit_segmented_variable(df[SIZE_VARIABLE[0]], SIZE_VARIABLE[1], CUTOFF_BYTES, fitter)
        # Plots diagnósticos por segmento
        for seg_key, label in [('small','Pequeño'), ('large','Grande')]:
            seg_fit = size_res['segments'][seg_key]['fit']
            if seg_fit and seg_fit['best_distribution'].get('params') is not None:
                fitter.create_diagnostic_plot(size_res['segments'][seg_key]['data'], seg_fit['best_distribution'], f"{SIZE_VARIABLE[1]} - {label}")
        # Plot combinado de mezcla
        plot_segmented_fit(df[SIZE_VARIABLE[0]], size_res)

        # Generar algunas muestras de demostración
        demo_samples = generate_from_segmented_model(size_res, size=5, random_state=42)
        print("Muestras generadas del modelo segmentado:", demo_samples)

        # Reporte simple en consola
        print("\nResumen Segmentación size_bytes:")
        for seg_key in ['small','large']:
            seg_fit = size_res['segments'][seg_key]['fit']
            weight = size_res['weights'][seg_key]
            if seg_fit:
                bd = seg_fit['best_distribution']
                stab = bd.get('explicit_param_stability', bd.get('param_stability', np.nan))
                print(f"  - Segmento {seg_key}: peso={weight:.2%}, dist={bd['distribution']}, BIC={bd['bic']:.1f}, KS={bd['cv_ks_mean']:.4f}, Estab={stab:.3f}")
            else:
                print(f"  - Segmento {seg_key}: peso={weight:.2%}, (sin ajuste por tamaño insuficiente)")

    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    main()
