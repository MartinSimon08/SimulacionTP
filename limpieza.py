import pandas as pd


df = pd.read_csv('hospital_sim_6_scenarios.csv')


df['NewTotalTimeInHospital'] = df['DocWaitTime'] + df['DocServiceTime']


df_filtrado = df.drop(
    columns=['MedWaitTime', 'MedServiceTime', 'TotalTimeInHospital']
)
df_filtrado = df_filtrado.rename(
    columns={'NewTotalTimeInHospital': 'TotalTimeInHospital'}
)


df_filtrado.to_csv('hospital_dataset.csv', index=False)