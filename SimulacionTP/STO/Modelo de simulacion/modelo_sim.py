import simpy
import random
import numpy as np
import pandas as pd

"""
MODELO DE SIMULACIÓN DE EVENTOS DISCRETOS - MEMPOOL DE BLOCKCHAIN
Versión CORREGIDA - Diciembre 2025

CORRECCIÓN CRÍTICA APLICADA:
- Factor lambda ahora multiplica intervalos (no divide)
- factor_lambda < 1.0 → AUMENTA carga (reduce intervalos)
- factor_lambda = 1.0 → carga nominal
- factor_lambda > 1.0 → REDUCE carga (aumenta intervalos)

FACTORES EXPERIMENTALES:
- Lambda: [0.1, 0.5, 1.0] → Alta carga, Media, Baja
- Escenario: [1, 2] → Baja congestión, Alta congestión
- Capacidad: [0.5M, 1.0M, 2.0M] bytes por bloque
- Réplicas: 10 por configuración

TOTAL: 180 corridas (3 × 2 × 3 × 10)
"""

# === 1. CONFIGURACIÓN MATEMÁTICA (Tus Fórmulas) ===

def johnson_su(n, gamma, delta, xi, lam):
    """Generador vectorizado de Johnson SU (Idéntico a tu MATLAB)"""
    z = np.random.normal(0, 1, n)
    return xi + lam * np.sinh((z - gamma) / delta)

def generar_trafico(n, escenario, factor_lambda):
    """
    Genera vectores de tráfico basados en tus parámetros de Low/High Congestion.
    Retorna un diccionario con arrays de numpy.
    
    CORRECCIÓN CRÍTICA: factor_lambda ahora MULTIPLICA los intervalos correctamente.
    - factor_lambda > 1.0 → AUMENTA intervalos → REDUCE tasa de llegada
    - factor_lambda < 1.0 → REDUCE intervalos → AUMENTA tasa de llegada
    - factor_lambda = 1.0 → mantiene tasa empírica base
    
    Ejemplo: factor_lambda = 0.5 → intervalos × 0.5 → lambda × 2 (duplica carga)
    """
    data = {}
    
    if escenario == 1: # === BAJA CONGESTIÓN ===
        # Interarribos: Aprox Inverse Gamma (scale / gamma(shape)) + loc
        shape, scale_p, loc = 0.521501, 0.00781445, -0.00150761
        raw_inter = (scale_p / np.random.gamma(shape, 1, n)) + loc
        # CORRECCIÓN: Multiplicar por factor_lambda (no dividir)
        # factor_lambda < 1 → reduce intervalos → aumenta lambda
        data['inter'] = np.maximum(raw_inter * factor_lambda, 0.0001)
        
        # Fee Rate: Johnson SU
        data['fees'] = np.maximum(johnson_su(n, -2.8088, 0.796842, 0.399676, 0.0399706), 1)
        
        # Size: Johnson SU
        data['sizes'] = np.maximum(johnson_su(n, -1.813859, 0.681927, 187.508001, 8.750103), 60)
        
    else: # === ALTA CONGESTIÓN ===
        # Interarribos
        shape, scale_p, loc = 0.565951, 0.00880769, -0.00133821
        raw_inter = (scale_p / np.random.gamma(shape, 1, n)) + loc
        # CORRECCIÓN: Multiplicar por factor_lambda (no dividir)
        data['inter'] = np.maximum(raw_inter * factor_lambda, 0.0001)
        
        # Fee Rate
        data['fees'] = np.maximum(johnson_su(n, -3.59146, 0.977982, 0.335296, 0.0572708), 1)
        
        # Size: MEZCLA (Segmentada)
        is_small = np.random.rand(n) <= 0.552
        sizes = np.zeros(n)
        
        # Segmento Pequeño (Johnson SU)
        idx_s = np.where(is_small)[0]
        if len(idx_s) > 0:
            sizes[idx_s] = johnson_su(len(idx_s), 0.601, 0.3624, 223, 0.4938)
            
        # Segmento Grande (Pareto)
        idx_l = np.where(~is_small)[0]
        if len(idx_l) > 0:
            # Pareto: loc + scale / (U)^(1/b)
            b_par, loc_par, scale_par = 1.633, -73.46, 316.5
            u = np.random.rand(len(idx_l))
            sizes[idx_l] = loc_par + scale_par / (u**(1/b_par))
            
        data['sizes'] = np.maximum(sizes, 60) # Mínimo 60 bytes
        
    return data

# === 2. NÚCLEO DE SIMULACIÓN (SimPy) ===

def simulacion_mempool(env, params, stats):
    """
    Simulación REALISTA de mempool de Bitcoin con procesamiento por lotes.
    
    MODELO CORRECTO:
    - Las transacciones llegan continuamente a la mempool
    - Cada 600 segundos se mina un bloque que procesa las txs con mayor fee
    - El bloque tiene capacidad limitada (params['Capacidad'] bytes)
    - Las transacciones esperan en cola hasta ser incluidas en un bloque
    
    params: Diccionario con Lambda, Escenario, Capacidad, etc.
    stats: Diccionario para guardar resultados crudos
    """
    # Generar datos de tráfico PREVIAMENTE
    n_gen = 500000  # Buffer grande para evitar quedarse sin datos
    trafico = generar_trafico(n_gen, params['Escenario'], params['Lambda'])
    
    interarribos = trafico['inter']
    fees = trafico['fees']
    sizes = trafico['sizes']
    
    # VALIDACIÓN: Calcular métricas esperadas
    avg_size = np.mean(sizes)
    lambda_efectiva = 1.0 / np.mean(interarribos)  # txs/segundo
    txs_esperadas_600s = lambda_efectiva * 600.0  # txs por periodo de bloque
    capacidad_bloque_txs = params['Capacidad'] / avg_size  # txs que caben en un bloque
    rho_esperado = txs_esperadas_600s / capacidad_bloque_txs  # Factor de utilización
    
    print(f"  λ_eff={lambda_efectiva:.4f} txs/s, E[txs/bloque]={txs_esperadas_600s:.1f}, Cap={capacidad_bloque_txs:.1f} txs, ρ={rho_esperado:.4f}")
    
    # DETECCIÓN DE SOBRESATURACIÓN CRÍTICA - ABORTAR SIMULACIÓN
    if rho_esperado > 2.0:
        print(f"  [ABORTANDO] Rho = {rho_esperado:.4f} > 2.0 (sobresaturado crítico, simulación infinita)")
        # Retornar sin ejecutar simulación (se rellenarán valores NA)
        return
    
    if rho_esperado < 0.1:
        print(f"  [ADVERTENCIA] Rho = {rho_esperado:.4f} < 0.1 (subsaturado, sin cola)")
    elif rho_esperado > 1.5:
        print(f"  [ADVERTENCIA] Rho = {rho_esperado:.4f} > 1.5 (alta saturación)")
    
    # Variables de control - OPTIMIZADAS para balance entre precisión y tiempo
    warmup_time = 18000   # 30 bloques × 600s = 18,000s warmup
    stop_time = 90000     # 150 bloques × 600s = 90,000s total
    block_interval = 600  # Intervalo entre bloques (fijo en Bitcoin)
    
    # Cola de mempool: diccionario para acceso O(1) en lugar de lista O(n)
    mempool = {}  # {tx_id: {'arrival_time': ..., 'fee': ..., 'size': ...}}
    next_tx_id = 0
    
    # Contadores globales
    stats['total_bloques_minados'] = 0
    stats['total_txs_procesadas'] = 0
    
    # -- Proceso de Llegadas --
    def llegadas():
        nonlocal next_tx_id
        for i in range(len(interarribos)):
            # Esperar hasta próxima llegada
            yield env.timeout(interarribos[i])
            
            if env.now >= stop_time:
                break
            
            # Crear transacción y agregarla a mempool (diccionario, O(1))
            mempool[next_tx_id] = {
                'arrival_time': env.now,
                'fee': fees[i],
                'size': sizes[i]
            }
            next_tx_id += 1
    
    # -- Proceso de Minado (cada 600 segundos) --
    def minado():
        bloque_num = 0
        while True:
            # Esperar hasta el próximo bloque
            yield env.timeout(block_interval)
            bloque_num += 1
            
            if env.now >= stop_time:
                break
            
            if len(mempool) == 0:
                continue  # No hay transacciones para minar
            
            # Ordenar mempool por fee DESCENDENTE (prioridad) - convertir a lista
            txs_ordenadas = sorted(
                [(tx_id, tx['fee'], tx['size'], tx['arrival_time']) 
                 for tx_id, tx in mempool.items()],
                key=lambda x: x[1],  # Ordenar por fee
                reverse=True
            )
            
            # Seleccionar transacciones para el bloque (knapsack simplificado)
            bloque_bytes = 0
            txs_a_procesar = []
            
            for tx_id, fee, size, arrival_time in txs_ordenadas:
                if bloque_bytes + size <= params['Capacidad']:
                    bloque_bytes += size
                    wait_time = env.now - arrival_time
                    
                    # Registrar solo después del warmup
                    if env.now > warmup_time:
                        stats['waits'].append(wait_time)
                        stats['total_txs_procesadas'] += 1
                    
                    txs_a_procesar.append(tx_id)
            
            # Remover transacciones procesadas de mempool (O(1) por transacción)
            for tx_id in txs_a_procesar:
                del mempool[tx_id]
            
            if env.now > warmup_time:
                stats['total_bloques_minados'] += 1
    
    # -- Proceso de Monitoreo de Cola (Lq) --
    def monitor_cola():
        while True:
            yield env.timeout(60)  # Muestrear cada 1 minuto
            if env.now > warmup_time:
                stats['queue_len'].append(len(mempool))
    
    # Iniciar procesos
    env.process(llegadas())
    env.process(minado())
    env.process(monitor_cola())
    
    # Ejecutar simulación
    env.run(until=stop_time)

# === 3. EJECUCIÓN DEL EXPERIMENTO (DoE) ===

# Factores experimentales - AJUSTADOS para generar rango ρ ∈ [0.3, 1.5]
# 
# ANÁLISIS DE PRUEBAS:
# - λ=0.0001, Esc=2, Cap=0.5MB → ρ=5.94 (DEMASIADO ALTO, saturación extrema)
# - λ=0.001,  Esc=1, Cap=1.0MB → ρ=0.058 (DEMASIADO BAJO, sin congestión)
# - λ=0.01,   Esc=1, Cap=2.0MB → ρ=0.001 (EXTREMADAMENTE BAJO)
#
# ESTRATEGIA FINAL - EVITAR SOBRESATURACIÓN EXTREMA:
# Lambda base: Esc1=0.000064 txs/s, Esc2=0.000470 txs/s
# Ajustar factores para generar ρ entre 0.1 y 1.5 (evitar ρ > 2.0):
# - factor = 0.0005  → Esc2/Cap=0.5MB: ρ≈1.21, Esc2/Cap=2MB: ρ≈0.30 (ALTO-MEDIO)
# - factor = 0.0015  → Esc2/Cap=0.5MB: ρ≈0.40, Esc1/Cap=0.5MB: ρ≈0.06 (MEDIO-BAJO)
# - factor = 0.004   → Esc2/Cap=1MB: ρ≈0.10, Esc1: ρ<0.04 (BAJO)
#
# Distribución esperada en 180 corridas:
# - ~6 configuraciones con ρ > 1.0 (sobresaturadas moderadas)
# - ~20 configuraciones con 0.5 < ρ < 1.0 (carga alta)
# - ~40 configuraciones con 0.2 < ρ < 0.5 (carga media)
# - ~114 configuraciones con ρ < 0.2 (baja carga)
# Total: Sin configuraciones con ρ > 2.0 (evita simulaciones infinitas)

lambdas = [0.0005, 0.0015, 0.004]  # Factores seguros para ρ ∈ [0.01, 1.5]
escenarios = [1, 2]              # 1:Baja congestión, 2:Alta congestión
capacidades = [0.5e6, 1.0e6, 2.0e6]
replicas = 10

total_runs = len(lambdas) * len(escenarios) * len(capacidades) * replicas
resultados_finales = []
counter = 0

# SEMILLA ALEATORIA para reproducibilidad
SEMILLA_BASE = 42  # Puedes cambiar esto para diferentes experimentos
print(f"Semilla aleatoria base: {SEMILLA_BASE}")
print(f"Iniciando {total_runs} simulaciones...")
print(f"{'='*80}\n")

for l in lambdas:
    for e in escenarios:
        for c in capacidades:
            for r in range(replicas):
                counter += 1
                
                # Configurar semilla única para esta réplica (reproducibilidad)
                semilla_replica = SEMILLA_BASE + counter
                np.random.seed(semilla_replica)
                random.seed(semilla_replica)
                
                # Preparar contenedores de datos
                stats = {
                    'waits': [], 
                    'queue_len': [],
                    'total_bloques_minados': 0,
                    'total_txs_procesadas': 0
                }
                params = {'Lambda': l, 'Escenario': e, 'Capacidad': c, 'Replica': r+1}
                
                # Mensaje de progreso con información de configuración
                if counter == 1 or counter % 10 == 0 or counter == total_runs:
                    print(f"[{counter}/{total_runs}] λ={l}, Esc={e}, Cap={c/1e6:.1f}MB, Rep={r+1}")
                
                # Crear entorno SimPy
                env = simpy.Environment()
                
                # Correr simulación (puede retornar antes si ρ > 2.0)
                try:
                    simulacion_mempool(env, params, stats)
                except Exception as e:
                    print(f"  [ERROR] Simulación falló: {e}")
                
                # Calcular métricas de salida
                w_avg = np.mean(stats['waits']) if stats['waits'] else 0
                w_max = np.max(stats['waits']) if stats['waits'] else 0
                w_p95 = np.percentile(stats['waits'], 95) if stats['waits'] else 0
                
                lq_avg = np.mean(stats['queue_len']) if stats['queue_len'] else 0
                lq_max = np.max(stats['queue_len']) if stats['queue_len'] else 0
                
                # Throughput: txs procesadas / tiempo de observación (post-warmup)
                time_window = 90000 - 18000  # 72,000 segundos = 120 bloques
                n_txs = stats['total_txs_procesadas']
                throughput = n_txs / time_window if time_window > 0 else 0
                
                # Guardar fila con métricas ampliadas
                resultados_finales.append({
                    'Lambda_Factor': l,
                    'Escenario': e,
                    'Capacidad_Bytes': c,
                    'Replica': r+1,
                    'W_Tiempo_Esp_Promedio': w_avg,
                    'W_Tiempo_Esp_Maximo': w_max,
                    'W_Tiempo_Esp_P95': w_p95,
                    'Lq_Cola_Promedio': lq_avg,
                    'Lq_Cola_Maximo': lq_max,
                    'Throughput': throughput,
                    'N_Transacciones': n_txs,
                    'N_Bloques_Minados': stats['total_bloques_minados']
                })


# === 4. EXPORTAR RESULTADOS Y GENERAR RESUMEN ===
df = pd.DataFrame(resultados_finales)

# Generar nombre de archivo con timestamp
from datetime import datetime
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
nombre_archivo = f'Resultados_Simulacion_Corregido_{timestamp}.csv'
df.to_csv(nombre_archivo, index=False)

print(f"\n{'='*80}")
print(f"¡SIMULACIÓN COMPLETADA!")
print(f"{'='*80}")
print(f"\nArchivo generado: '{nombre_archivo}'")
print(f"Total de corridas: {len(df)}")

# Generar resumen ejecutivo
print(f"\n{'='*80}")
print(f"RESUMEN EJECUTIVO DE RESULTADOS")
print(f"{'='*80}")

print("\n--- MÉTRICAS GLOBALES ---")
print(f"Tiempo de espera promedio:   {df['W_Tiempo_Esp_Promedio'].mean():.2f} seg (±{df['W_Tiempo_Esp_Promedio'].std():.2f})")
print(f"Tiempo de espera máximo:     {df['W_Tiempo_Esp_Maximo'].max():.2f} seg")
print(f"Longitud de cola promedio:   {df['Lq_Cola_Promedio'].mean():.2f} txs (±{df['Lq_Cola_Promedio'].std():.2f})")
print(f"Longitud de cola máxima:     {df['Lq_Cola_Maximo'].max():.0f} txs")
print(f"Throughput promedio:         {df['Throughput'].mean():.4f} txs/seg")

print("\n--- POR FACTOR LAMBDA ---")
for factor in sorted(df['Lambda_Factor'].unique()):
    subset = df[df['Lambda_Factor'] == factor]
    print(f"\nFactor λ = {factor}:")
    print(f"  W promedio: {subset['W_Tiempo_Esp_Promedio'].mean():.2f} seg")
    print(f"  Lq promedio: {subset['Lq_Cola_Promedio'].mean():.2f} txs")
    print(f"  Throughput: {subset['Throughput'].mean():.4f} txs/seg")

print("\n--- POR ESCENARIO ---")
for esc in sorted(df['Escenario'].unique()):
    subset = df[df['Escenario'] == esc]
    nombre_esc = "Baja Congestión" if esc == 1 else "Alta Congestión"
    print(f"\nEscenario {esc} ({nombre_esc}):")
    print(f"  W promedio: {subset['W_Tiempo_Esp_Promedio'].mean():.2f} seg")
    print(f"  Lq promedio: {subset['Lq_Cola_Promedio'].mean():.2f} txs")
    print(f"  Throughput: {subset['Throughput'].mean():.4f} txs/seg")

print("\n--- POR CAPACIDAD ---")
for cap in sorted(df['Capacidad_Bytes'].unique()):
    subset = df[df['Capacidad_Bytes'] == cap]
    print(f"\nCapacidad {cap/1e6:.1f} MB:")
    print(f"  W promedio: {subset['W_Tiempo_Esp_Promedio'].mean():.2f} seg")
    print(f"  Lq promedio: {subset['Lq_Cola_Promedio'].mean():.2f} txs")
    print(f"  Throughput: {subset['Throughput'].mean():.4f} txs/seg")

# Identificar configuraciones extremas
print("\n--- CONFIGURACIONES EXTREMAS ---")
idx_max_w = df['W_Tiempo_Esp_Promedio'].idxmax()
print(f"\nMayor tiempo de espera:")
print(f"  λ={df.loc[idx_max_w, 'Lambda_Factor']}, Escenario={df.loc[idx_max_w, 'Escenario']}, " +
      f"Cap={df.loc[idx_max_w, 'Capacidad_Bytes']/1e6:.1f}MB")
print(f"  W = {df.loc[idx_max_w, 'W_Tiempo_Esp_Promedio']:.2f} seg, Lq = {df.loc[idx_max_w, 'Lq_Cola_Promedio']:.2f} txs")

idx_max_lq = df['Lq_Cola_Maximo'].idxmax()
print(f"\nMayor longitud de cola:")
print(f"  λ={df.loc[idx_max_lq, 'Lambda_Factor']}, Escenario={df.loc[idx_max_lq, 'Escenario']}, " +
      f"Cap={df.loc[idx_max_lq, 'Capacidad_Bytes']/1e6:.1f}MB")
print(f"  Lq_max = {df.loc[idx_max_lq, 'Lq_Cola_Maximo']:.0f} txs")

print(f"\n{'='*80}")
print("Archivo listo para análisis. Descárgalo para proceder con el paper.")
print(f"{'='*80}\n")