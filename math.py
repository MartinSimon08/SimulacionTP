import pandas as pd


def cargar_datos(ruta_csv):
  """Carga el dataset de la simulación de la guardia médica desde un archivo CSV."""
  df = pd.read_csv(ruta_csv)
  return df


def calcular_totales_manuales(df):
  """Calcula totales globales y sumatorias (conteos y sumas de duraciones)

  para respaldar demostraciones y cálculos 'a mano' en el informe.
  """
  total_atenciones = len(df)
  suma_servicio = df["DocServiceTime"].sum()
  suma_espera = df["DocWaitTime"].sum()
  suma_permanencia = df["TotalTimeInHospital"].sum()

  media_servicio_manual = (
      suma_servicio / total_atenciones if total_atenciones > 0 else 0
  )
  media_espera_manual = (
      suma_espera / total_atenciones if total_atenciones > 0 else 0
  )
  media_permanencia_manual = (
      suma_permanencia / total_atenciones if total_atenciones > 0 else 0
  )

  resultados = {
      "Total_Atenciones": total_atenciones,
      "Suma_DocServiceTime": suma_servicio,
      "Suma_DocWaitTime": suma_espera,
      "Suma_TotalTimeInHospital": suma_permanencia,
      "Media_DocServiceTime_Manual": media_servicio_manual,
      "Media_DocWaitTime_Manual": media_espera_manual,
      "Media_TotalTime_Manual": media_permanencia_manual,
  }
  return resultados


def calcular_metricas_por_escenario(df):
  """Agrupa el dataset por Escenario y cantidad de médicos,

  calculando los promedios de tiempo de espera, servicio y permanencia total.
  """
  resumen = (
      df.groupby(["Scenario", "NumDoctors", "PeakLimit"])
      .agg(
          Pacientes_Total=("PatientID", "count"),
          Avg_DocWaitTime=("DocWaitTime", "mean"),
          Max_DocWaitTime=("DocWaitTime", "max"),
          Avg_DocServiceTime=("DocServiceTime", "mean"),
          Avg_TotalTime=("TotalTimeInHospital", "mean"),
      )
      .reset_index()
  )
  return resumen


def analizar_por_prioridad(df):
  """Calcula métricas de desempeño desglosadas por nivel de prioridad del paciente."""
  resumen_prioridad = (
      df.groupby("Priority")
      .agg(
          Cantidad_Pacientes=("PatientID", "count"),
          Avg_DocWaitTime=("DocWaitTime", "mean"),
          Avg_TotalTime=("TotalTimeInHospital", "mean"),
      )
      .reset_index()
  )
  return resumen_prioridad


def analizar_por_pico_demanda(df):
  """Compara el comportamiento del sistema entre períodos de alta demanda (Peak)

  y baja demanda (Non-Peak).
  """
  resumen_pico = (
      df.groupby("IsPeakArrival")
      .agg(
          Cantidad_Pacientes=("PatientID", "count"),
          Avg_DocWaitTime=("DocWaitTime", "mean"),
          Avg_TotalTime=("TotalTimeInHospital", "mean"),
      )
      .reset_index()
  )
  resumen_pico["Condicion"] = resumen_pico["IsPeakArrival"].map(
      {1: "Pico (Peak)", 0: "Normal (Non-Peak)"}
  )
  return resumen_pico


if __name__ == "__main__":
  ruta_archivo = "hospital_sim_6_scenarios.csv"

  try:
    datos = cargar_datos(ruta_archivo)

    print("--- 1. CÁLCULOS GLOBALES PARA DEMOSTRACIÓN 'A MANO' ---")
    totales = calcular_totales_manuales(datos)
    for clave, valor in totales.items():
      if isinstance(valor, float):
        print(f"{clave}: {valor:.2f}")
      else:
        print(f"{clave}: {valor}")

    print("\n--- 2. RESUMEN GENERAL POR ESCENARIO ---")
    tabla_escenarios = calcular_metricas_por_escenario(datos)
    print(tabla_escenarios.to_string(index=False))

    print("\n--- 3. ANÁLISIS SEGÚN PRIORIDAD DE PACIENTES ---")
    tabla_prioridad = analizar_por_prioridad(datos)
    print(tabla_prioridad.to_string(index=False))

    print("\n--- 4. COMPARATIVA SEGÚN DEMANDA (PEAK VS NON-PEAK) ---")
    tabla_pico = analizar_por_pico_demanda(datos)
    print(
        tabla_pico[[
            "Condicion",
            "Cantidad_Pacientes",
            "Avg_DocWaitTime",
            "Avg_TotalTime",
        ]].to_string(index=False)
    )

  except FileNotFoundError:
    print(
        f"No se encontró el archivo '{ruta_archivo}'. Verifica que esté en la"
        " misma carpeta."
    )