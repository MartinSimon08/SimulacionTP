import pandas as pd

# Cargar tu archivo CSV (reemplaza por el nombre real de tu archivo)
df = pd.read_csv('hospital_dataset.csv')

# 1. Tiempos de servicio (extraídos directo de la columna, sin cambios)
service_times = df['DocServiceTime'].dropna()
service_times.to_csv(
    'datos_servicio_easyfit.txt', index=False, header=False
)

# 2. Tiempos entre arribos (CORREGIDO: agrupado por Scenario y RunID)
# Ordenamos por escenario, corrida y tiempo de arribo
df_sorted = df.sort_values(['Scenario', 'RunID', 'ArrivalTime'])

# Calculamos la diferencia (.diff()) por cada corrida independiente
inter_arrival_times = df_sorted.groupby(['Scenario', 'RunID'])[
    'ArrivalTime'
].diff()

# Eliminamos los valores nulos (el primer paciente de cada corrida no tiene anterior)
inter_arrival_times = inter_arrival_times.dropna()

# Exportar a texto para EasyFit
inter_arrival_times.to_csv(
    'datos_arribos_easyfit.txt', index=False, header=False
)

print('¡Ahora sí! Archivos listos para EasyFit.')