import pandas as pd
import numpy as np

df = pd.read_csv('Resultados_Rapido_20251207_194507.csv')

print('=== ANÁLISIS DE RESULTADOS FINALES ===\n')
print(f'Total corridas: {len(df)}')
print(f'Corridas con W>0: {(df["W_Tiempo_Esp_Promedio"]>0).sum()} ({100*(df["W_Tiempo_Esp_Promedio"]>0).sum()/len(df):.1f}%)')
print(f'Corridas con Lq>0: {(df["Lq_Cola_Promedio"]>0).sum()} ({100*(df["Lq_Cola_Promedio"]>0).sum()/len(df):.1f}%)')

print(f'\n=== ESTADÍSTICAS GLOBALES (solo corridas válidas) ===')
df_valid = df[df['W_Tiempo_Esp_Promedio']>0]
print(f'Corridas válidas: {len(df_valid)}')
print(f'W promedio: {df_valid["W_Tiempo_Esp_Promedio"].mean():.1f} seg ({df_valid["W_Tiempo_Esp_Promedio"].mean()/60:.1f} min)')
print(f'W desv.std: {df_valid["W_Tiempo_Esp_Promedio"].std():.1f} seg')
print(f'W máximo global: {df_valid["W_Tiempo_Esp_Maximo"].max():.1f} seg ({df_valid["W_Tiempo_Esp_Maximo"].max()/60:.1f} min)')
print(f'Lq promedio: {df_valid["Lq_Cola_Promedio"].mean():.1f} txs')
print(f'Lq desv.std: {df_valid["Lq_Cola_Promedio"].std():.1f} txs')
print(f'Lq máximo global: {df_valid["Lq_Cola_Maximo"].max():.0f} txs')
print(f'Throughput promedio: {df_valid["Throughput"].mean():.4f} txs/seg')

print(f'\n=== EFECTOS PRINCIPALES ===')
print('\nPOR FACTOR LAMBDA:')
lambda_stats = df.groupby('Lambda_Factor').agg({
    'W_Tiempo_Esp_Promedio': ['mean', 'std'],
    'Lq_Cola_Promedio': ['mean', 'std'],
    'Throughput': 'mean',
    'N_Transacciones': 'sum'
}).round(2)
print(lambda_stats)

print(f'\nPOR ESCENARIO:')
esc_stats = df.groupby('Escenario').agg({
    'W_Tiempo_Esp_Promedio': ['mean', 'std'],
    'Lq_Cola_Promedio': ['mean', 'std'],
    'Throughput': 'mean'
}).round(2)
print(esc_stats)

print(f'\nPOR CAPACIDAD:')
cap_stats = df.groupby('Capacidad_Bytes').agg({
    'W_Tiempo_Esp_Promedio': ['mean', 'std'],
    'Lq_Cola_Promedio': ['mean', 'std'],
    'Throughput': 'mean'
}).round(2)
print(cap_stats)

print(f'\n=== INTERACCIONES ===')
print('\nLambda × Escenario:')
int_lambda_esc = df.groupby(['Lambda_Factor', 'Escenario'])['W_Tiempo_Esp_Promedio'].mean().unstack()
print(int_lambda_esc.round(1))

print('\n=== TOP 5 CONFIGURACIONES MÁS CONGESTIONADAS ===')
top5 = df.nlargest(5, 'W_Tiempo_Esp_Promedio')[['Lambda_Factor', 'Escenario', 'Capacidad_Bytes', 'W_Tiempo_Esp_Promedio', 'Lq_Cola_Promedio', 'N_Transacciones']]
print(top5.to_string(index=False))

print(f'\n=== VALIDACIÓN DE COHERENCIA ===')
print('\nCorridas con W>0 pero Lq=0 (inconsistente):')
inconsistent = df[(df['W_Tiempo_Esp_Promedio']>0) & (df['Lq_Cola_Promedio']==0)]
print(f'  {len(inconsistent)} corridas')

print('\nCorridas con N_Transacciones>0 pero W=0 (subsaturadas):')
subsaturated = df[(df['N_Transacciones']>0) & (df['W_Tiempo_Esp_Promedio']==0)]
print(f'  {len(subsaturated)} corridas')

print('\n=== RESUMEN PARA PAPER ===')
print(f'\nTotal de corridas ejecutadas: {len(df)}')
print(f'Corridas con congestión (W>0): {len(df_valid)} ({100*len(df_valid)/len(df):.1f}%)')
print(f'Rango de W: {df_valid["W_Tiempo_Esp_Promedio"].min():.0f}s - {df_valid["W_Tiempo_Esp_Promedio"].max():.0f}s')
print(f'Rango de Lq: {df_valid["Lq_Cola_Promedio"].min():.1f} - {df_valid["Lq_Cola_Promedio"].max():.1f} txs')
print(f'Total transacciones procesadas: {df["N_Transacciones"].sum():,}')
