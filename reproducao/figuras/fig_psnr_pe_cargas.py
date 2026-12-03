"""PSNR x P_E (SRNet, 60 épocas, BOSSBase 128) nas cargas 0,4, 0,2 e 0,0625 bpp.

Lê o resumo da rodada boss_longo60 gravado por reproducao/resumir.py (mesma fonte da Tabela 7).
Uso: python fig_psnr_pe_cargas.py            (lê ../saida/resumo_boss_longo60.csv)
     python fig_psnr_pe_cargas.py <resumo.csv> <saida_sem_ext>
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

AQUI = pathlib.Path(__file__).resolve().parent
caminho, saida = (sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else \
    (AQUI.parent / "saida" / "resumo_boss_longo60.csv", AQUI / "saida" / "graf_psnr_pe_cargas")
dados = {}
for l in csv.DictReader(open(caminho)):
    if l["conjunto"] == "boss" and l["tamanho"] == "128" and l["detector"] == "srnet_cur" and l["psnr"] != "nan":
        dados[(l["metodo"], float(l["bpp"]))] = (float(l["psnr"]), float(l["pe_media"]))

METODOS = [  # chave no csv, rótulo, cor
    ("hibrido", "híbrido (este trabalho)", "#c2416b"),
    ("HILL", "HILL", "#e0900f"),
    ("suniward", "S-UNIWARD", "#4c6fd1"),
    ("utgan", "custo do zero", "#9b59c9"),
    ("unif", "±1 uniforme", "#6f9a1f"),
    ("lsb_subst", "LSB subst.", "#868b94"),
]  # ocultação profunda (P_E = 0, ~37 dB) fica fora da escala; ver Tabela 6
CARGAS = [(0.4, "o", "0,4 bpp"), (0.2, "s", "0,2 bpp"), (0.0625, "^", "0,0625 bpp")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebe8e1"})
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.axhline(0.5, color="#868b94", lw=0.8, ls=":")
ax.text(51, 0.505, "acaso ($P_E$ = 0,5)", fontsize=7.5, color="#5a6066", va="bottom")

for chave, rot, cor in METODOS:
    pts = [(b, *dados[(chave, b)]) for b, _, _ in CARGAS if (chave, b) in dados]
    if len(pts) > 1:
        ax.plot([p[1] for p in pts], [p[2] for p in pts], color=cor, lw=1.6 if chave == "hibrido" else 1.0,
                alpha=0.9, zorder=2)
    for b, ps, pe in pts:
        m = dict((c, mk) for c, mk, _ in CARGAS)[b]
        ax.plot(ps, pe, m, color=cor, ms=6.5 if chave == "hibrido" else 5.5, mec="white", mew=0.6, zorder=3)
    # rótulo ao lado do ponto de menor carga medida
    b, ps, pe = pts[-1]
    dx, dy, ha = 0.4, 0.0, "left"
    if chave == "hibrido":
        dy = 0.012
    if chave == "HILL":
        dy = -0.022
    ax.text(ps + dx, pe + dy, rot, color=cor, fontsize=8, va="center", ha=ha,
            fontweight="bold" if chave == "hibrido" else "normal")

fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
ax.set_xlim(50, 75); ax.set_ylim(-0.03, 0.56)
ax.set_xlabel("PSNR (dB)"); ax.set_ylabel("$P_E$ (SRNet)  · maior = mais seguro")
leg = [Line2D([], [], marker=m, ls="", color="#4c5360", mec="white", label=t) for _, m, t in CARGAS]
ax.legend(handles=leg, title="carga", loc="center left", frameon=False, fontsize=8, title_fontsize=8)
ax.text(50.3, -0.02, "S-UNIWARD e custo do zero não foram medidos a 0,0625 bpp.", fontsize=6.8,
        color="#5a6066")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{saida}.{ext}", dpi=200)
print("gravado", saida)
