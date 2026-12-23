import pandas as pd
import numpy as np

# Cargar resultados
df = pd.read_csv('Resultados_Simulacion_Corregido_20251207_035843.csv')

print('=== ANALISIS DE RESULTADOS CORREGIDOS ===\n')
print(f'Total de corridas: {len(df)}')
print(f'Corridas con W=0: {(df["W_Tiempo_Esp_Promedio"] == 0).sum()} ({100*(df["W_Tiempo_Esp_Promedio"] == 0).sum()/len(df):.1f}%)')
print(f'Corridas con Lq=0: {(df["Lq_Cola_Promedio"] == 0).sum()} ({100*(df["Lq_Cola_Promedio"] == 0).sum()/len(df):.1f}%)')
print(f'Corridas con N_Transacciones=0: {(df["N_Transacciones"] == 0).sum()} ({100*(df["N_Transacciones"] == 0).sum()/len(df):.1f}%)')

print(f'\nThroughput promedio: {df["Throughput"].mean():.4f} txs/seg')
print(f'Throughput max: {df["Throughput"].max():.4f} txs/seg')
print(f'N_Transacciones promedio: {df["N_Transacciones"].mean():.1f}')
print(f'N_Transacciones max: {df["N_Transacciones"].max()}')

print('\n=== ESTADISTICAS POR FACTOR ===')
print('\nPor Lambda Factor:')
print(df.groupby('Lambda_Factor')[['W_Tiempo_Esp_Promedio', 'Lq_Cola_Promedio', 'Throughput', 'N_Transacciones']].mean())

print('\nPor Escenario:')
print(df.groupby('Escenario')[['W_Tiempo_Esp_Promedio', 'Lq_Cola_Promedio', 'Throughput', 'N_Transacciones']].mean())

print('\nPor Capacidad:')
print(df.groupby('Capacidad_Bytes')[['W_Tiempo_Esp_Promedio', 'Lq_Cola_Promedio', 'Throughput', 'N_Transacciones']].mean())

# Análisis de varianza por factor
print('\n=== VARIANZA DE THROUGHPUT POR FACTOR ===')
print(f'Lambda Factor: CV = {df.groupby("Lambda_Factor")["Throughput"].std().mean() / df.groupby("Lambda_Factor")["Throughput"].mean().mean():.3f}')
print(f'Escenario: CV = {df.groupby("Escenario")["Throughput"].std().mean() / df.groupby("Escenario")["Throughput"].mean().mean():.3f}')
print(f'Capacidad: CV = {df.groupby("Capacidad_Bytes")["Throughput"].std().mean() / df.groupby("Capacidad_Bytes")["Throughput"].mean().mean():.3f}')

# Corridas con throughput no nulo
df_nonzero = df[df['N_Transacciones'] > 0]
print(f'\n=== CORRIDAS CON TRANSACCIONES (N={len(df_nonzero)}) ===')
print(f'Throughput promedio: {df_nonzero["Throughput"].mean():.4f} txs/seg')
print(f'Throughput std: {df_nonzero["Throughput"].std():.4f} txs/seg')
print(f'N_Transacciones promedio: {df_nonzero["N_Transacciones"].mean():.1f}')
print(f'N_Transacciones std: {df_nonzero["N_Transacciones"].std():.1f}')
