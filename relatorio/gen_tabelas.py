"""Gera as tabelas LaTeX do relatório diretamente dos CSVs (evita erro de transcrição)."""
import json

import pandas as pd

R = "../resultados/"
t = pd.read_csv(R + "resultados_finais.csv")
reg = json.load(open(R + "registro_modelos.json"))
ROT = {"baseline_fp32": "Baseline FP32", "controle_ft_fp32": "Controle (+5 ép. FT)",
       "poda_ne50_fp32": "Poda NE 50\\%", "poda_ne70_fp32": "Poda NE 70\\%",
       "poda_ne90_fp32": "Poda NE 90\\%", "poda_e30_fp32": "Poda E 30\\%",
       "poda_e50_fp32": "Poda E 50\\%", "poda_e70_fp32": "Poda E 70\\%",
       "quant_dinamica_int8": "Quant. dinâmica INT8", "ptq_int8": "PTQ INT8",
       "qat_int8": "QAT INT8", "poda_e50_ptq_int8": "\\textbf{Poda E 50\\% + PTQ}"}


def br(x, d=2):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pval(p):
    if p >= 0.999:
        return "--"
    if p < 0.001:
        return "$<$0,001"
    return br(p, 3)


def delta(d):
    if abs(d) < 0.005:
        return "--"
    return ("+" if d > 0 else "$-$") + br(abs(d), 2)


linhas = []
for _, r in t.iterrows():
    sep = "\\addlinespace[2pt]\n" if r.nome in ("poda_ne50_fp32", "poda_e30_fp32",
                                                 "quant_dinamica_int8", "poda_e50_ptq_int8") else ""
    linhas.append(sep + " & ".join([
        ROT[r.nome], br(r.acuracia * 100), delta(r.delta_acc_pp), pval(r.mcnemar_p),
        f"{int(r.params_nao_nulos if pd.notna(r.params_nao_nulos) else r.params)/1000:.1f}".replace(".", ","),
        br(r.macs / 1e6, 1), br(r.tamanho_mb * 1024, 0), br(r.lat_mediana_ms, 3),
        br(r.throughput_img_s, 0), br(r.mem_pico_inferencia_mb, 0)]) + " \\\\")
tab = r"""\begin{table}[H]
\centering\footnotesize\setlength{\tabcolsep}{3.2pt}
\caption{Resultados de todas as configurações no conjunto de teste (10\,000 imagens), com 1 thread.
$\Delta$ = diferença de acurácia em relação ao baseline; $p$ = teste de McNemar exato contra o baseline;
Parâm. = parâmetros não nulos (mil); Lat. = mediana com lote 1; Thr. = throughput com lote 256;
Mem. = pico de RSS na inferência com lote 256. Latência, throughput e memória são medianas de 3
execuções independentes em ordem aleatória.}
\label{tab:principal}
\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
\multirow{2}{*}{Configuração} & Acur. & $\Delta$ & \multirow{2}{*}{$p$} & Parâm. & MACs & Tam. & Lat. & Thr. & Mem. \\
 & (\%) & (p.p.) & & (k) & (M) & (KB) & (ms) & (img/s) & (MB)\\
\midrule
""" + "\n".join(linhas) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open("tab_principal.tex", "w").write(tab)

# tabela de ganhos relativos
g = []
for _, r in t.iterrows():
    if r.nome == "controle_ft_fp32":
        continue
    g.append(" & ".join([ROT[r.nome], br(r.compressao_x) + "$\\times$", br(r.compressao_gzip_x) + "$\\times$",
                         br(r.reducao_macs_x) + "$\\times$", br(r.speedup_lat_x) + "$\\times$",
                         br(r.speedup_thr_x) + "$\\times$",
                         br(r.lat_mediana_ms_2t, 3), br(r.throughput_img_s_2t, 0)]) + " \\\\")
tab2 = r"""\begin{table}[H]
\centering\small\setlength{\tabcolsep}{5pt}
\caption{Ganhos relativos ao baseline (1 thread) e medições com 2 threads. ``gzip'' = razão entre
os arquivos comprimidos, que revela a esparsidade da poda não estruturada.}
\label{tab:ganhos}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Redução / aceleração (1 thread)} & \multicolumn{2}{c}{2 threads}\\
\cmidrule(lr){2-6}\cmidrule(l){7-8}
Configuração & Arquivo & gzip & MACs & Latência & Throughput & Lat. (ms) & Thr. (img/s)\\
\midrule
""" + "\n".join(g) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open("tab_ganhos.tex", "w").write(tab2)

# custo de otimização
c = []
for n in ["controle_ft_fp32", "poda_ne50_fp32", "poda_e50_fp32", "quant_dinamica_int8", "ptq_int8",
          "qat_int8", "poda_e50_ptq_int8"]:
    c.append(f"{ROT[n]} & {br(reg[n]['tempo_otimizacao_s'], 1)} \\\\")
open("tab_custo.tex", "w").write("\n".join(c))
print(open("tab_principal.tex").read())
print(open("tab_ganhos.tex").read())
