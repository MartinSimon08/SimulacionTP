"""
Analisis estadistico de hospital_dataset.csv
Trabajo Final - Simulacion (Comision S42, UTN FRLP)
Autores: Forlini, Simon Martin & Vetere, Ulises
"""

import csv
import math
import os
import statistics
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "hospital_dataset.csv")


def anova_unifactorial(grupos):
    k = len(grupos)
    n_tot = sum(len(g) for g in grupos)
    media_global = sum(sum(g) for g in grupos) / n_tot
    ss_b = sum(len(g) * (statistics.mean(g) - media_global) ** 2 for g in grupos)
    ss_w = sum(sum((x - statistics.mean(g)) ** 2 for x in g) for g in grupos)
    return (ss_b / (k - 1)) / (ss_w / (n_tot - k)), k - 1, n_tot - k


def brown_forsythe(grupos):
    z = [[abs(x - statistics.median(g)) for x in g] for g in grupos]
    return anova_unifactorial(z)


def prueba_chi2_exponencial(datos, nombre):
    m_tot = len(datos)
    lam = 1.0 / statistics.mean(datos)
    m_bins = math.floor(1 + math.log2(m_tot))  # Regla de Sturges
    x_min, x_max = min(datos), max(datos)
    ancho = (x_max - x_min) / m_bins

    clases = []
    for i in range(m_bins):
        lo = x_min + i * ancho
        hi = x_min + (i + 1) * ancho
        fo = sum(1 for x in datos if (lo <= x < hi) or (i == m_bins - 1 and x == hi))
        p_lo = 0.0 if i == 0 else (1.0 - math.exp(-lam * lo))
        p_hi = 1.0 if i == m_bins - 1 else (1.0 - math.exp(-lam * hi))
        clases.append([lo, hi, fo, m_tot * (p_hi - p_lo)])

    # Criterio de Cochran / validez de Pearson (FE >= 5)
    agrupadas = []
    for c in clases:
        if agrupadas and agrupadas[-1][3] < 5.0:
            agrupadas[-1][1] = c[1]
            agrupadas[-1][2] += c[2]
            agrupadas[-1][3] += c[3]
        else:
            agrupadas.append(c)
    if len(agrupadas) > 1 and agrupadas[-1][3] < 5.0:
        agrupadas[-2][1] = agrupadas[-1][1]
        agrupadas[-2][2] += agrupadas[-1][2]
        agrupadas[-2][3] += agrupadas[-1][3]
        agrupadas.pop()

    chi2 = sum(((c[2] - c[3]) ** 2) / c[3] for c in agrupadas)
    gl = len(agrupadas) - 2
    print(f"  {nombre}: M={m_tot}, intervalos={len(agrupadas)}, gl={gl}, Chi2={chi2:,.2f}")


def main():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    escenarios = [
        "Staffing_1Doc",
        "Baseline_2Doc_240Peak",
        "Staffing_3Doc",
        "Staffing_4Doc",
        "Peak_120Min",
        "Peak_360Min",
    ]
    por_esc = defaultdict(list)
    for r in filas:
        por_esc[r["Scenario"]].append(r)

    max_diff = max(
        abs(float(r["TotalTimeInHospital"]) - (float(r["DocWaitTime"]) + float(r["DocServiceTime"])))
        for r in filas
    )
    print(f"Registros totales: {len(filas):,} | Max |W - (Wq + S)|: {max_diff:.8f}")

    a_peak, a_non, s_all = [], [], []
    for r in filas:
        s_all.append(float(r["DocServiceTime"]))

    for sc in escenarios:
        corridas = defaultdict(list)
        for r in por_esc[sc]:
            corridas[r["RunID"]].append(r)
        for rl in corridas.values():
            rl.sort(key=lambda x: float(x["ArrivalTime"]))
            for i in range(1, len(rl)):
                dt = float(rl[i]["ArrivalTime"]) - float(rl[i - 1]["ArrivalTime"])
                if rl[i]["IsPeakArrival"] == "1":
                    a_peak.append(dt)
                else:
                    a_non.append(dt)

    print("\nEstadisticos de entrada:")
    for nombre, arr in [("A_peak", a_peak), ("A_non_peak", a_non), ("S", s_all)]:
        m, sd = statistics.mean(arr), statistics.stdev(arr)
        print(f"  {nombre:10s}: n={len(arr):5d}, media={m:.4f}, sd={sd:.4f}, CV={sd/m:.4f}")

    print("\nPrueba Chi2 contra Exponencial:")
    prueba_chi2_exponencial(a_peak, "A_peak")
    prueba_chi2_exponencial(a_non, "A_non_peak")
    prueba_chi2_exponencial(s_all, "S")

    t_crit = 2.009575
    resumen_corridas = {}
    print("\nResumen por escenario (n=50 replicas):")
    for sc in escenarios:
        corridas = defaultdict(list)
        for r in por_esc[sc]:
            corridas[r["RunID"]].append(r)
        wqs = [statistics.mean(float(r["DocWaitTime"]) for r in v) for v in corridas.values()]
        ss = [statistics.mean(float(r["DocServiceTime"]) for r in v) for v in corridas.values()]
        ws = [statistics.mean(float(r["TotalTimeInHospital"]) for r in v) for v in corridas.values()]
        resumen_corridas[sc] = wqs
        mwq, sdwq = statistics.mean(wqs), statistics.stdev(wqs)
        ci_lo = mwq - t_crit * sdwq / math.sqrt(len(wqs))
        ci_hi = mwq + t_crit * sdwq / math.sqrt(len(wqs))
        print(f"  {sc:22s}: Wq={mwq:7.2f} IC95=[{ci_lo:7.2f}; {ci_hi:7.2f}], S={statistics.mean(ss):5.2f}, W={statistics.mean(ws):7.2f}")

    f_doc, df1_d, df2_d = anova_unifactorial([resumen_corridas[s] for s in ["Staffing_1Doc", "Baseline_2Doc_240Peak", "Staffing_3Doc", "Staffing_4Doc"]])
    bf_doc, _, _ = brown_forsythe([resumen_corridas[s] for s in ["Staffing_1Doc", "Baseline_2Doc_240Peak", "Staffing_3Doc", "Staffing_4Doc"]])
    f_pk, df1_p, df2_p = anova_unifactorial([resumen_corridas[s] for s in ["Peak_120Min", "Baseline_2Doc_240Peak", "Peak_360Min"]])
    bf_pk, _, _ = brown_forsythe([resumen_corridas[s] for s in ["Peak_120Min", "Baseline_2Doc_240Peak", "Peak_360Min"]])

    print(f"\nANOVA NumDoctors: F({df1_d},{df2_d})={f_doc:,.2f} | Brown-Forsythe={bf_doc:.2f}")
    print(f"ANOVA PeakLimit : F({df1_p},{df2_p})={f_pk:,.2f} | Brown-Forsythe={bf_pk:.2f}")


if __name__ == "__main__":
    main()
