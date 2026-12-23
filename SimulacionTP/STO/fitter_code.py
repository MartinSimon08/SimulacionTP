import pandas as pd
from fitter import Fitter
import matplotlib.pyplot as plt
import os
import warnings
import logging
from datetime import datetime
import numpy as np
import scipy.stats as stats
from sklearn.model_selection import KFold

# --- CONFIGURACIÓN ---

# Suprimir advertencias y logs para una salida más limpia
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

# 1. ARCHIVO A ANALIZAR: Apuntar al archivo de datos CRUDO y COMPLETO de la captura.
ARCHIVO_CSV = "mempool_data_final_20250922_110158.csv" # Reemplazar si tienes otro nombre

# 2. DISTRIBUCIONES CANDIDATAS: Ampliadas para mejor ajuste técnico
# Tiempos: Ampliado para capturar mejor procesos no-Poisson y comportamiento en ráfagas
DIST_PARA_TIEMPOS = ['expon', 'gamma', 'weibull_min', 'lognorm', 'invgamma']
# Valores positivos: Agregadas distribuciones de cola pesada para outliers
DIST_PARA_VALORES_POSITIVOS = ['lognorm', 'gamma', 'weibull_min', 'pareto', 'burr']

# 3. VARIABLES A ANALIZAR: Incluimos 'inter_arrival_seconds'.
VARIABLES_CONFIG = [
    ('inter_arrival_seconds', "Tiempos entre Llegadas (s)", DIST_PARA_TIEMPOS),
    ('fee_rate_sats_per_byte', "Tasas de Comisión (sats/byte)", DIST_PARA_VALORES_POSITIVOS),
    ('size_bytes', "Tamaños de Transacción (bytes)", DIST_PARA_VALORES_POSITIVOS)
]


def cargar_y_preparar_datos():
    """Carga, valida y prepara los datos del archivo CSV."""
    try:
        # Usamos abspath para una ruta a prueba de errores
        ruta_archivo = os.path.join(os.path.dirname(os.path.abspath(__file__)), ARCHIVO_CSV)
        df = pd.read_csv(ruta_archivo)
        print(f"✅ Datos cargados: {len(df):,} filas desde {ARCHIVO_CSV}")
        
        # --- CÁLCULO DE TIEMPOS ENTRE LLEGADAS ---
        # Este paso ahora funcionará porque el CSV original tiene 'timestamp_utc'
        print("   -> Calculando tiempos entre llegadas a partir de timestamps...")
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
        df = df.sort_values(by='timestamp_utc')
        df['inter_arrival_seconds'] = df['timestamp_utc'].diff().dt.total_seconds()
        
        return df
        
    except FileNotFoundError:
        raise FileNotFoundError(f"No se encontró el archivo: {ARCHIVO_CSV}")
    except KeyError as e:
        raise KeyError(f"El archivo CSV debe contener la columna {e} para los cálculos.")


def mostrar_estadisticas(datos, nombre_variable):
    """Muestra estadísticas descriptivas de la variable."""
    print(f"\n📈 ESTADÍSTICAS - {nombre_variable}")
    print("-" * 50)
    datos_validos = datos.dropna()
    print(f"   Total observaciones: {len(datos_validos):,}")
    if not datos_validos.empty:
        print(f"   Media: {datos_validos.mean():.4f}")
        print(f"   Mediana: {datos_validos.median():.4f}")
        print(f"   Desv. estándar: {datos_validos.std():.4f}")
        print(f"   Rango: [{datos_validos.min():.4f}, {datos_validos.max():.4f}]")


def analizar_caracteristicas_distribucion(datos, nombre_variable):
    """
    Analiza características específicas de la distribución para mejorar selección.
    Detecta colas pesadas, asimetría, y comportamiento de outliers.
    """
    datos_filtrados = datos[datos > 0].dropna()
    
    print(f"\n🔍 ANÁLISIS DE CARACTERÍSTICAS - {nombre_variable}")
    print("-" * 60)
    
    # Estadísticas de forma
    from scipy import stats as scipy_stats
    skewness = scipy_stats.skew(datos_filtrados)
    kurtosis = scipy_stats.kurtosis(datos_filtrados)
    
    print(f"   Asimetría (skewness): {skewness:.4f}")
    print(f"   Curtosis (kurtosis): {kurtosis:.4f}")
    
    # Análisis de outliers
    Q1 = datos_filtrados.quantile(0.25)
    Q3 = datos_filtrados.quantile(0.75)
    IQR = Q3 - Q1
    outliers_leves = datos_filtrados[(datos_filtrados > Q3 + 1.5*IQR)].count()
    outliers_extremos = datos_filtrados[(datos_filtrados > Q3 + 3*IQR)].count()
    
    print(f"   Outliers leves (>Q3+1.5*IQR): {outliers_leves}")
    print(f"   Outliers extremos (>Q3+3*IQR): {outliers_extremos}")
    
    # Análisis de cola pesada
    percentil_99 = datos_filtrados.quantile(0.99)
    percentil_95 = datos_filtrados.quantile(0.95)
    ratio_cola = percentil_99 / percentil_95
    
    print(f"   Ratio P99/P95: {ratio_cola:.4f}")
    
    # Recomendaciones automáticas
    caracteristicas = {
        'asimetria_alta': skewness > 2,
        'cola_pesada': ratio_cola > 3,
        'muchos_outliers': outliers_extremos > len(datos_filtrados) * 0.01,
        'curtosis_alta': kurtosis > 5
    }
    
    print("\n   🎯 CARACTERÍSTICAS DETECTADAS:")
    if caracteristicas['asimetria_alta']:
        print("   • Asimetría alta → Favorece lognormal, gamma")
    if caracteristicas['cola_pesada']:
        print("   • Cola pesada → Favorece pareto, burr")
    if caracteristicas['muchos_outliers']:
        print("   • Muchos outliers → Evitar distribuciones simples")
    if caracteristicas['curtosis_alta']:
        print("   • Curtosis alta → Favorece distribuciones flexibles")
    
    return caracteristicas


def validacion_robusta(datos, distribuciones_candidatas):
    """
    Implementa validación cruzada, bootstrap y criterios de información para selección robusta.
    Previene sobreajuste mediante múltiples métricas de evaluación.
    """
    datos_filtrados = datos[datos > 0].dropna()
    
    if len(datos_filtrados) < 100:
        print("   ⚠️ Dataset pequeño: validación cruzada limitada")
        n_splits = 3
    else:
        n_splits = 5
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    resultados = {}
    
    print(f"   🔄 Validación robusta ({n_splits}-fold + bootstrap) + criterios de información...")
    
    for dist_name in distribuciones_candidatas:
        try:
            dist = getattr(stats, dist_name)
            scores_cv = []
            log_likelihoods = []
            bootstrap_params = []
            
            # Validación cruzada
            for train_idx, val_idx in kf.split(datos_filtrados):
                train_data = datos_filtrados.iloc[train_idx]
                val_data = datos_filtrados.iloc[val_idx]
                
                # Ajustar en entrenamiento
                params = dist.fit(train_data)
                bootstrap_params.append(params)
                
                # Evaluar en validación (KS test)
                ks_stat, _ = stats.kstest(val_data, lambda x: dist.cdf(x, *params))
                scores_cv.append(ks_stat)
                
                # Log-likelihood en validación
                try:
                    ll = np.sum(dist.logpdf(val_data, *params))
                    if not np.isfinite(ll):
                        ll = -np.inf
                    log_likelihoods.append(ll)
                except Exception:
                    log_likelihoods.append(-np.inf)
            
            # Validación bootstrap adicional para estabilidad de parámetros
            bootstrap_samples = []
            for _ in range(10):  # 10 muestras bootstrap
                boot_sample = np.random.choice(datos_filtrados, size=len(datos_filtrados), replace=True)
                try:
                    boot_params = dist.fit(boot_sample)
                    bootstrap_samples.append(boot_params)
                except Exception:
                    pass
            
            # Calcular estabilidad de parámetros
            param_stability = 1.0  # Valor por defecto
            if len(bootstrap_samples) > 5:
                param_matrix = np.array(bootstrap_samples)
                param_cv_scores = []
                for i in range(param_matrix.shape[1]):
                    param_cv = np.std(param_matrix[:, i]) / (np.mean(param_matrix[:, i]) + 1e-10)
                    param_cv_scores.append(param_cv)
                param_stability = np.mean(param_cv_scores)
            
            # Métricas en dataset completo
            params_full = dist.fit(datos_filtrados)
            n_params = len(params_full)
            n_obs = len(datos_filtrados)
            
            try:
                log_likelihood_full = np.sum(dist.logpdf(datos_filtrados, *params_full))
                if not np.isfinite(log_likelihood_full):
                    log_likelihood_full = -np.inf
            except Exception:
                log_likelihood_full = -np.inf
            
            # Criterios de información
            aic = -2 * log_likelihood_full + 2 * n_params
            bic = -2 * log_likelihood_full + n_params * np.log(n_obs)
            hqic = -2 * log_likelihood_full + 2 * n_params * np.log(np.log(n_obs))
            
            # Test KS en dataset completo
            ks_full, p_value = stats.kstest(datos_filtrados, lambda x: dist.cdf(x, *params_full))
            
            # Detección mejorada de sobreajuste
            overfitting_score = 0
            if bic < -5000:  # BIC demasiado bajo
                overfitting_score += 2
            if np.mean(scores_cv) < 0.05:  # CV-KS demasiado bajo
                overfitting_score += 2
            if param_stability > 0.5:  # Parámetros inestables
                overfitting_score += 1
            if log_likelihood_full > 0:  # Log-likelihood positivo (sospechoso)
                overfitting_score += 1
            
            resultados[dist_name] = {
                'cv_ks_mean': np.mean(scores_cv),
                'cv_ks_std': np.std(scores_cv),
                'cv_ll_mean': np.mean(log_likelihoods),
                'ks_full': ks_full,
                'p_value': p_value,
                'aic': aic,
                'bic': bic,
                'hqic': hqic,
                'log_likelihood': log_likelihood_full,
                'params': params_full,
                'n_params': n_params,
                'param_stability': param_stability,
                'overfitting_score': overfitting_score
            }
            
        except Exception as e:
            print(f"   ❌ Error en {dist_name}: {str(e)[:50]}...")
            resultados[dist_name] = {
                'cv_ks_mean': np.inf,
                'cv_ks_std': np.inf,
                'cv_ll_mean': -np.inf,
                'ks_full': np.inf,
                'p_value': 0.0,
                'aic': np.inf,
                'bic': np.inf,
                'hqic': np.inf,
                'log_likelihood': -np.inf,
                'params': None,
                'n_params': 0,
                'param_stability': np.inf,
                'overfitting_score': 10
            }
    
    return resultados


def ajustar_distribuciones(datos, distribuciones_candidatas):
    """Ajusta un conjunto específico de distribuciones a los datos usando validación robusta."""
    datos_filtrados = datos[datos > 0].dropna()
    porcentaje = (len(datos_filtrados) / len(datos.dropna())) * 100
    
    print(f"   Analizando {len(datos_filtrados):,} obs. válidas (>0) ({porcentaje:.1f}% del total)")
    print(f"   Distribuciones candidatas: {distribuciones_candidatas}")
    
    # Usar validación robusta en lugar del fitter tradicional
    resultados_robustos = validacion_robusta(datos_filtrados, distribuciones_candidatas)
    
    print("   ✅ Validación robusta completada!")
    return resultados_robustos


def mostrar_ranking(resultados_robustos):
    """Muestra el ranking de las mejores distribuciones basado en criterios robustos."""
    
    # Crear DataFrame para ordenar por BIC (mejor criterio para evitar sobreajuste)
    ranking_data = []
    for dist_name, metricas in resultados_robustos.items():
        ranking_data.append({
            'distribucion': dist_name,
            'bic': metricas['bic'],
            'aic': metricas['aic'],
            'cv_ks_mean': metricas['cv_ks_mean'],
            'p_value': metricas['p_value']
        })
    
    df_ranking = pd.DataFrame(ranking_data)
    df_ranking = df_ranking.sort_values(by='bic')  # Menor BIC = mejor
    
    print("\n🏆 RANKING DE DISTRIBUCIONES (Validación Robusta):")
    print("-" * 80)
    print(f"{'#':<3}{'Distribución':<15}{'BIC':<12}{'AIC':<12}{'CV-KS':<12}{'p-value':<12}")
    print("-" * 80)
    
    for i, row in df_ranking.iterrows():
        if np.isfinite(row['bic']):
            print(f"{i+1:<3}{row['distribucion']:<15}{row['bic']:<12.2f}{row['aic']:<12.2f}"
                  f"{row['cv_ks_mean']:<12.4f}{row['p_value']:<12.4f}")
        else:
            print(f"{i+1:<3}{row['distribucion']:<15}{'FALLÓ':<12}{'FALLÓ':<12}{'FALLÓ':<12}{'FALLÓ':<12}")
    
    return df_ranking


def crear_grafico(datos, mejor_dist_nombre, mejor_params, nombre_variable):
    """Crea y muestra el gráfico comparativo de la mejor distribución."""
    print(f"\n📊 Generando gráfico para {nombre_variable}...")
    
    datos_filtrados = datos[datos > 0].dropna()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histograma de datos empíricos
    ax1.hist(datos_filtrados, bins=50, density=True, alpha=0.7, color='lightblue', 
             edgecolor='black', label='Datos Empíricos')
    
    # Distribución ajustada
    dist = getattr(stats, mejor_dist_nombre)
    x_range = np.linspace(datos_filtrados.min(), datos_filtrados.max(), 1000)
    y_fitted = dist.pdf(x_range, *mejor_params)
    ax1.plot(x_range, y_fitted, 'r-', linewidth=2, 
             label=f'{mejor_dist_nombre.upper()} Ajustada')
    
    ax1.set_title(f'Ajuste de Distribución: {nombre_variable}')
    ax1.set_xlabel('Valor')
    ax1.set_ylabel('Densidad de Probabilidad')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Q-Q plot para validar ajuste
    theoretical_quantiles = np.linspace(0.01, 0.99, 100)
    theoretical_values = dist.ppf(theoretical_quantiles, *mejor_params)
    empirical_quantiles = np.percentile(datos_filtrados, theoretical_quantiles * 100)
    
    ax2.scatter(theoretical_values, empirical_quantiles, alpha=0.6, color='blue')
    
    # Línea de referencia perfecta
    min_val = min(theoretical_values.min(), empirical_quantiles.min())
    max_val = max(theoretical_values.max(), empirical_quantiles.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ajuste Perfecto')
    
    ax2.set_title('Q-Q Plot: Validación del Ajuste')
    ax2.set_xlabel('Cuantiles Teóricos')
    ax2.set_ylabel('Cuantiles Empíricos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f"Análisis Robusto: {nombre_variable}", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def seleccion_inteligente_distribucion(resultados_robustos, ranking_df, caracteristicas, nombre_variable):
    """
    Selecciona la mejor distribución considerando criterios técnicos específicos
    y características de los datos.
    """
    print(f"\n🎯 SELECCIÓN INTELIGENTE PARA {nombre_variable.upper()}")
    print("-" * 60)
    
    # Criterios específicos por tipo de variable
    if 'tiempo' in nombre_variable.lower():
        # Para tiempos entre llegadas
        criterios_especiales = {
            'expon': 0,  # Penalización por simplicidad excesiva
            'gamma': -500,  # Bonus por flexibilidad apropiada
            'weibull_min': -200,  # Bonus moderado
            'lognorm': -100,  # Bonus por capturar asimetría
            'invgamma': -300   # Bonus por flexibilidad
        }
    else:
        # Para valores económicos/tamaños
        criterios_especiales = {
            'lognorm': -300,  # Bonus fuerte para datos económicos
            'gamma': -100,
            'weibull_min': -50,
            'pareto': -400 if caracteristicas.get('cola_pesada', False) else 100,  # Bonus si cola pesada
            'burr': -300 if caracteristicas.get('curtosis_alta', False) else 200   # Bonus si curtosis alta
        }
    
    # Calcular score ajustado
    scores_ajustados = []
    for _, row in ranking_df.iterrows():
        dist_name = row['distribucion']
        bic_original = row['bic']
        cv_ks = row['cv_ks_mean']
        
        # Aplicar bonificaciones/penalizaciones
        ajuste = criterios_especiales.get(dist_name, 0)
        bic_ajustado = bic_original + ajuste
        
        # Penalización por CV-KS alto
        if cv_ks > 0.4:
            bic_ajustado += 1000  # Penalización severa
        elif cv_ks > 0.2:
            bic_ajustado += 200   # Penalización moderada
        
        scores_ajustados.append({
            'distribucion': dist_name,
            'bic_original': bic_original,
            'bic_ajustado': bic_ajustado,
            'cv_ks': cv_ks,
            'ajuste_aplicado': ajuste
        })
    
    # Reordenar por BIC ajustado
    scores_ajustados.sort(key=lambda x: x['bic_ajustado'])
    
    print("   RANKING CON CRITERIOS INTELIGENTES:")
    print("   Dist.        BIC Orig.   BIC Ajust.  CV-KS    Ajuste")
    print("   " + "-" * 55)
    
    for i, score in enumerate(scores_ajustados[:3]):
        print(f"   {i+1}. {score['distribucion']:<10} {score['bic_original']:>8.1f}   "
              f"{score['bic_ajustado']:>8.1f}   {score['cv_ks']:>6.4f}   {score['ajuste_aplicado']:>6.0f}")
    
    # Seleccionar la mejor con criterios ajustados
    mejor_ajustado = scores_ajustados[0]
    mejor_dist_nombre = mejor_ajustado['distribucion']
    
    print(f"\n   ✅ SELECCIÓN FINAL: {mejor_dist_nombre.upper()}")
    print(f"   Justificación: BIC ajustado {mejor_ajustado['bic_ajustado']:.1f}")
    
    return mejor_dist_nombre, scores_ajustados


def extraer_mejores_parametros(resultados_robustos, ranking_df, caracteristicas=None, nombre_variable=""):
    """Extrae los parámetros de la mejor distribución con selección inteligente."""
    
    # Usar selección inteligente si hay características disponibles
    if caracteristicas is not None:
        mejor_dist_nombre, scores_ajustados = seleccion_inteligente_distribucion(
            resultados_robustos, ranking_df, caracteristicas, nombre_variable
        )
    else:
        # Fallback a selección tradicional
        mejor_dist_nombre = ranking_df.iloc[0]['distribucion']
    
    metricas = resultados_robustos[mejor_dist_nombre]
    
    # Detectar overfitting en la mejor opción y aplicar fallback si es necesario
    overfitting_detectado = False
    razon_rechazo = []
    
    # Verificaciones más estrictas
    if metricas['bic'] < -10000:  # BIC extremadamente bajo
        overfitting_detectado = True
        razon_rechazo.append("BIC sospechosamente bajo")
    
    if metricas['cv_ks_mean'] < 0.05:  # CV-KS demasiado bajo para datos reales
        overfitting_detectado = True
        razon_rechazo.append("Validación cruzada KS muy baja")
    
    if hasattr(metricas, 'overfitting_score') and metricas['overfitting_score'] >= 3:
        overfitting_detectado = True
        razon_rechazo.append("Score de overfitting alto")
    
    # Si se detecta overfitting, usar la segunda mejor opción
    if overfitting_detectado and len(ranking_df) > 1:
        print(f"   🚨 OVERFITTING DETECTADO en {mejor_dist_nombre.upper()}")
        print(f"   Razones: {', '.join(razon_rechazo)}")
        print("   ➡️ Aplicando FALLBACK a segunda mejor opción...")
        
        mejor_dist_nombre = ranking_df.iloc[1]['distribucion']
        metricas = resultados_robustos[mejor_dist_nombre]
        
        print(f"   ✅ Seleccionando {mejor_dist_nombre.upper()} como alternativa robusta")
    
    print(f"\n🎯 MEJOR DISTRIBUCIÓN (Validación Robusta): {mejor_dist_nombre.upper()}")
    if overfitting_detectado:
        print("   📍 NOTA: Selección con fallback anti-overfitting")
    
    print(f"   BIC (criterio principal): {metricas['bic']:.4f}")
    print(f"   AIC: {metricas['aic']:.4f}")
    print(f"   Validación Cruzada KS: {metricas['cv_ks_mean']:.6f} ± {metricas['cv_ks_std']:.6f}")
    print(f"   p-value KS: {metricas['p_value']:.6f}")
    print(f"   Log-Likelihood: {metricas['log_likelihood']:.4f}")
    
    if hasattr(metricas, 'param_stability'):
        print(f"   Estabilidad de parámetros: {metricas['param_stability']:.4f}")
    
    print("   Parámetros para Simulink:")
    if metricas['params'] is not None:
        if mejor_dist_nombre == 'expon':
            print(f"     loc: {metricas['params'][0]:.6f}")
            print(f"     scale: {metricas['params'][1]:.6f}")
        elif mejor_dist_nombre == 'lognorm':
            print(f"     s: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'gamma':
            print(f"     a: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'weibull_min':
            print(f"     c: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'pareto':
            print(f"     b: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'burr':
            print(f"     c: {metricas['params'][0]:.6f}")
            print(f"     d: {metricas['params'][1]:.6f}")
            print(f"     loc: {metricas['params'][2]:.6f}")
            print(f"     scale: {metricas['params'][3]:.6f}")
        elif mejor_dist_nombre == 'invgamma':
            print(f"     a: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
    
    # Verificación final de robustez
    if not overfitting_detectado and metricas['bic'] > -5000 and metricas['cv_ks_mean'] > 0.02:
        print("   ✅ Resultado robusto: No se detecta sobreajuste")
    elif overfitting_detectado:
        print("   ⚠️ Resultado con fallback: Overfitting evitado automáticamente")
    else:
        print("   ⚠️ Monitorear: Algunas métricas en zona de riesgo")
    
    return {
        'nombre': mejor_dist_nombre, 
        'parametros': metricas['params'], 
        'bic': metricas['bic'],
        'aic': metricas['aic'],
        'cv_ks_mean': metricas['cv_ks_mean'],
        'cv_ks_std': metricas['cv_ks_std'],
        'p_value': metricas['p_value'],
        'log_likelihood': metricas['log_likelihood'],
        'overfitting_detectado': overfitting_detectado,
        'fallback_aplicado': overfitting_detectado,
        'param_stability': metricas.get('param_stability', 'N/A')
    }
    """Extrae los parámetros de la mejor distribución según criterios robustos con fallback anti-overfitting."""
    
    # Detectar overfitting en la mejor opción y aplicar fallback si es necesario
    mejor_idx = 0
    mejor_dist_nombre = ranking_df.iloc[mejor_idx]['distribucion']
    metricas = resultados_robustos[mejor_dist_nombre]
    
    # Criterios estrictos de detección de overfitting
    overfitting_detectado = False
    razon_rechazo = []
    
    # Verificaciones más estrictas
    if metricas['bic'] < -10000:  # BIC extremadamente bajo
        overfitting_detectado = True
        razon_rechazo.append("BIC sospechosamente bajo")
    
    if metricas['cv_ks_mean'] < 0.05:  # CV-KS demasiado bajo para datos reales
        overfitting_detectado = True
        razon_rechazo.append("Validación cruzada KS muy baja")
    
    if hasattr(metricas, 'overfitting_score') and metricas['overfitting_score'] >= 3:
        overfitting_detectado = True
        razon_rechazo.append("Score de overfitting alto")
    
    # Si se detecta overfitting, usar la segunda mejor opción
    if overfitting_detectado and len(ranking_df) > 1:
        print(f"   🚨 OVERFITTING DETECTADO en {mejor_dist_nombre.upper()}")
        print(f"   Razones: {', '.join(razon_rechazo)}")
        print(f"   ➡️ Aplicando FALLBACK a segunda mejor opción...")
        
        mejor_idx = 1
        mejor_dist_nombre = ranking_df.iloc[mejor_idx]['distribucion']
        metricas = resultados_robustos[mejor_dist_nombre]
        
        print(f"   ✅ Seleccionando {mejor_dist_nombre.upper()} como alternativa robusta")
    
    print(f"\n🎯 MEJOR DISTRIBUCIÓN (Validación Robusta): {mejor_dist_nombre.upper()}")
    if overfitting_detectado:
        print(f"   📍 NOTA: Selección con fallback anti-overfitting")
    
    print(f"   BIC (criterio principal): {metricas['bic']:.4f}")
    print(f"   AIC: {metricas['aic']:.4f}")
    print(f"   Validación Cruzada KS: {metricas['cv_ks_mean']:.6f} ± {metricas['cv_ks_std']:.6f}")
    print(f"   p-value KS: {metricas['p_value']:.6f}")
    print(f"   Log-Likelihood: {metricas['log_likelihood']:.4f}")
    
    if hasattr(metricas, 'param_stability'):
        print(f"   Estabilidad de parámetros: {metricas['param_stability']:.4f}")
    
    print("   Parámetros para Simulink:")
    if metricas['params'] is not None:
        if mejor_dist_nombre == 'expon':
            print(f"     loc: {metricas['params'][0]:.6f}")
            print(f"     scale: {metricas['params'][1]:.6f}")
        elif mejor_dist_nombre == 'lognorm':
            print(f"     s: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'gamma':
            print(f"     a: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
        elif mejor_dist_nombre == 'weibull_min':
            print(f"     c: {metricas['params'][0]:.6f}")
            print(f"     loc: {metricas['params'][1]:.6f}")
            print(f"     scale: {metricas['params'][2]:.6f}")
    
    # Verificación final de robustez
    if not overfitting_detectado and metricas['bic'] > -5000 and metricas['cv_ks_mean'] > 0.02:
        print("   ✅ Resultado robusto: No se detecta sobreajuste")
    elif overfitting_detectado:
        print("   ⚠️ Resultado con fallback: Overfitting evitado automáticamente")
    else:
        print("   ⚠️ Monitorear: Algunas métricas en zona de riesgo")
    
    return {
        'nombre': mejor_dist_nombre, 
        'parametros': metricas['params'], 
        'bic': metricas['bic'],
        'aic': metricas['aic'],
        'cv_ks_mean': metricas['cv_ks_mean'],
        'cv_ks_std': metricas['cv_ks_std'],
        'p_value': metricas['p_value'],
        'log_likelihood': metricas['log_likelihood'],
        'overfitting_detectado': overfitting_detectado,
        'fallback_aplicado': overfitting_detectado,
        'param_stability': metricas.get('param_stability', 'N/A')
    }


def analizar_variable(datos_columna, nombre_variable, distribuciones_candidatas):
    """Función principal para analizar una variable con criterios inteligentes mejorados."""
    print(f"\n{'='*60}")
    print(f"🔬 ANÁLISIS INTELIGENTE: {nombre_variable.upper()}")
    print(f"{'='*60}")
    
    mostrar_estadisticas(datos_columna, nombre_variable)
    caracteristicas = analizar_caracteristicas_distribucion(datos_columna, nombre_variable)
    resultados_robustos = ajustar_distribuciones(datos_columna, distribuciones_candidatas)
    ranking_df = mostrar_ranking(resultados_robustos)
    
    # Extraer mejor distribución con criterios inteligentes
    mejor_dist = extraer_mejores_parametros(resultados_robustos, ranking_df, caracteristicas, nombre_variable)
    
    # Crear gráfico con la mejor distribución
    crear_grafico(datos_columna, mejor_dist['nombre'], mejor_dist['parametros'], nombre_variable)
    
    # Preparamos un diccionario completo con todos los resultados para esta variable
    datos_validos = datos_columna.dropna()
    resultado_completo = {
        'variable': nombre_variable,
        'estadisticas': {
            'total_observaciones': len(datos_validos),
            'media': float(datos_validos.mean()),
            'mediana': float(datos_validos.median()),
            'desviacion_estandar': float(datos_validos.std()),
            'minimo': float(datos_validos.min()),
            'maximo': float(datos_validos.max())
        },
        'caracteristicas': caracteristicas,
        'mejor_distribucion': mejor_dist,
        'todas_las_distribuciones': resultados_robustos,
        'ranking': ranking_df.to_dict('records')
    }
    return resultado_completo


def generar_reporte(resultados, nombre_archivo):
    """Genera un reporte completo y detallado con métricas robustas en un archivo de texto."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open(nombre_archivo, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("REPORTE DE ANÁLISIS ROBUSTO - MEMPOOL BITCOIN\n")
        f.write("="*80 + "\n")
        f.write(f"Archivo de datos: {ARCHIVO_CSV}\n")
        f.write(f"Fecha y hora del reporte: {timestamp}\n")
        f.write("Metodología: Validación cruzada + Criterios de información (BIC/AIC)\n")
        f.write("Objetivo: Prevenir sobreajuste y asegurar generalización\n\n")
        
        # Resumen ejecutivo con métricas robustas
        f.write("--- RESUMEN EJECUTIVO (ANÁLISIS INTELIGENTE) ---\n")
        for res in resultados:
            mejor = res['mejor_distribucion']
            fallback_status = " [FALLBACK]" if mejor.get('fallback_aplicado', False) else ""
            f.write(f"• {res['variable']}: {mejor['nombre'].upper()}{fallback_status} ")
            f.write(f"(BIC: {mejor['bic']:.3f}, CV-KS: {mejor['cv_ks_mean']:.6f})\n")
        
        f.write("\n" + "="*80 + "\n\n")
        
        # Detalles por variable
        for i, res in enumerate(resultados, 1):
            f.write(f"--- {i}. ANÁLISIS DETALLADO: {res['variable'].upper()} ---\n\n")
            
            # Estadísticas
            stats = res['estadisticas']
            f.write("ESTADÍSTICAS DESCRIPTIVAS:\n")
            f.write(f"  Observaciones: {stats['total_observaciones']:,}\n")
            f.write(f"  Media: {stats['media']:.6f}\n")
            f.write(f"  Mediana: {stats['mediana']:.6f}\n")
            f.write(f"  Desviación Estándar: {stats['desviacion_estandar']:.6f}\n")
            f.write(f"  Rango: [{stats['minimo']:.6f}, {stats['maximo']:.6f}]\n\n")
            
            # Características de la distribución
            if 'caracteristicas' in res:
                caract = res['caracteristicas']
                f.write("CARACTERÍSTICAS DE LA DISTRIBUCIÓN:\n")
                f.write(f"  Asimetría alta: {'Sí' if caract.get('asimetria_alta', False) else 'No'}\n")
                f.write(f"  Cola pesada: {'Sí' if caract.get('cola_pesada', False) else 'No'}\n")
                f.write(f"  Muchos outliers: {'Sí' if caract.get('muchos_outliers', False) else 'No'}\n")
                f.write(f"  Curtosis alta: {'Sí' if caract.get('curtosis_alta', False) else 'No'}\n\n")
            
            # Ranking completo de distribuciones
            f.write("RANKING DE TODAS LAS DISTRIBUCIONES:\n")
            for rank_item in res['ranking']:
                f.write(f"  {rank_item['distribucion']}: BIC={rank_item['bic']:.3f}, ")
                f.write(f"AIC={rank_item['aic']:.3f}, CV-KS={rank_item['cv_ks_mean']:.6f}\n")
            f.write("\n")
            
            # Mejor distribución
            mejor = res['mejor_distribucion']
            f.write("MEJOR DISTRIBUCIÓN (SELECCIÓN ROBUSTA):\n")
            f.write(f"  Nombre: {mejor['nombre'].upper()}\n")
            f.write(f"  BIC (criterio principal): {mejor['bic']:.6f}\n")
            f.write(f"  AIC: {mejor['aic']:.6f}\n")
            f.write(f"  Validación Cruzada KS: {mejor['cv_ks_mean']:.6f} ± {mejor['cv_ks_std']:.6f}\n")
            f.write(f"  p-value (KS test): {mejor['p_value']:.6f}\n")
            f.write(f"  Log-Likelihood: {mejor['log_likelihood']:.6f}\n")
            
            f.write("  Parámetros para Simulink:\n")
            if mejor['parametros'] is not None:
                if mejor['nombre'] == 'expon':
                    f.write(f"    loc: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][1]:.6f}\n")
                elif mejor['nombre'] == 'lognorm':
                    f.write(f"    s: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][2]:.6f}\n")
                elif mejor['nombre'] == 'gamma':
                    f.write(f"    a: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][2]:.6f}\n")
                elif mejor['nombre'] == 'weibull_min':
                    f.write(f"    c: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][2]:.6f}\n")
                elif mejor['nombre'] == 'burr':
                    f.write(f"    c: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    d: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][2]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][3]:.6f}\n")
                elif mejor['nombre'] == 'pareto':
                    f.write(f"    b: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][2]:.6f}\n")
                elif mejor['nombre'] == 'invgamma':
                    f.write(f"    a: {mejor['parametros'][0]:.6f}\n")
                    f.write(f"    loc: {mejor['parametros'][1]:.6f}\n")
                    f.write(f"    scale: {mejor['parametros'][2]:.6f}\n")
            
            # Verificación de robustez
            f.write("\n  VERIFICACIÓN DE ROBUSTEZ:\n")
            if mejor.get('fallback_aplicado', False):
                f.write("  🚨 FALLBACK APLICADO: Overfitting detectado en primera opción\n")
                f.write("  ✅ Selección robusta: Segunda mejor distribución utilizada\n")
            elif mejor['bic'] < -5000 or mejor['cv_ks_mean'] < 0.02:
                f.write("  ⚠️ MONITOREAR: Algunas métricas en zona de riesgo\n")
            else:
                f.write("  ✅ Resultado robusto: No se detecta sobreajuste\n")
            
            # Información adicional de estabilidad
            if 'param_stability' in mejor and mejor['param_stability'] != 'N/A':
                f.write(f"  Estabilidad de parámetros: {mejor['param_stability']:.4f}\n")
            
            f.write("\n\n")
        
        # Notas metodológicas
        f.write("--- NOTAS METODOLÓGICAS (ANÁLISIS INTELIGENTE) ---\n")
        f.write("• BIC (Bayesian Information Criterion): Criterio principal de selección\n")
        f.write("• Validación Cruzada: 5-fold para evaluar generalización\n")
        f.write("• Bootstrap: 10 muestras para evaluar estabilidad de parámetros\n")
        f.write("• Análisis de características: Asimetría, curtosis, outliers, colas pesadas\n")
        f.write("• Selección inteligente: Criterios específicos por tipo de variable\n")
        f.write("• Distribuciones expandidas: Incluyendo pareto, burr para colas pesadas\n")
        f.write("• Test KS: Kolmogorov-Smirnov para bondad de ajuste\n")
        f.write("• Fallback automático: Segunda mejor opción si se detecta overfitting\n")
        f.write("• Umbrales estrictos: BIC < -10000 y CV-KS < 0.05 como alertas\n")
        f.write("• Metodología optimizada para máxima precisión técnica\n")
    
    print(f"\n💾 Reporte robusto guardado en: {nombre_archivo}")


def main():
    """Función principal del script."""
    print("🚀 ANÁLISIS DE DISTRIBUCIONES - MEMPOOL BITCOIN")
    print("="*60)
    
    try:
        datos = cargar_y_preparar_datos()
        
        resultados_finales = []
        for columna, nombre, dist_candidatas in VARIABLES_CONFIG:
            resultado = analizar_variable(datos[columna], nombre, dist_candidatas)
            resultados_finales.append(resultado)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre_reporte = f"reporte_distribucion_inteligente_{timestamp}.txt"
        generar_reporte(resultados_finales, nombre_reporte)
        
        print(f"\n{'='*60}")
        print("🎉 ANÁLISIS INTELIGENTE COMPLETADO")
        print(f"{'='*60}")
        print(f"\n📄 Reporte inteligente guardado: {nombre_reporte}")
        
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"\n❌ ERROR: {e}")
        print("   Verifica que el archivo CSV esté en el directorio correcto y contenga las columnas necesarias.")
        
    except Exception as e:
        print(f"\n❌ ERROR INESPERADO: {e}")


if __name__ == "__main__":
    main()

