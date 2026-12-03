# -*- coding: utf-8 -*-
"""Funções de desenho (caixas, setas, paleta) e gráficos das Fases 0 a 3, lidos de runs/.

Usado por gerar_figuras_artigo.py; não precisa ser executado diretamente.
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[2]   # raiz do repositório (lê runs/)
SAIDA = pathlib.Path(__file__).resolve().parent / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#8a8f93", "axes.labelcolor": "#2b2f33", "xtick.color": "#5a6066",
    "ytick.color": "#5a6066", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e6e8", "grid.linewidth": 0.6, "legend.frameon": False,
})

# cores: papel das caixas nos diagramas
TINTA, MUDO = "#1f2428", "#5f676d"
COR = {
    "in":  ("#eef1ee", "#7b8388"),
    "acc": ("#e1eef2", "#1d6a80"),
    "adv": ("#ece6f5", "#6a4c9c"),
    "out": ("#e3f1e7", "#2f7a4b"),
    "":    ("#ffffff", "#9aa2a7"),
}
SKIP = "#b06a14"
# séries (paleta categórica validada): denso = slot 1, residual = slot 2, 3ª série = slot 3
DENSO, RESID, TERC = "#2a78d6", "#eb6834", "#1baf7a"


# ------------------------------------------------------------------ diagramas
def tela(w, h, escala=0.0105):
    fig = plt.figure(figsize=(w * escala, h * escala))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off"); ax.grid(False)
    return fig, ax


def caixa(ax, x, y, w, t, s="", k="", h=58):
    face, borda = COR[k]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6",
                                fc=face, ec=borda, lw=1.1))
    if s:
        ax.text(x + w / 2, y + h / 2 - 8, t, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color=TINTA, family="DejaVu Sans Mono")
        ax.text(x + w / 2, y + h / 2 + 11, s, ha="center", va="center", fontsize=7.6,
                color=MUDO, family="DejaVu Sans Mono")
    else:
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color=TINTA, family="DejaVu Sans Mono")


def seta(ax, x1, y1, x2, y2, cor=MUDO, ls="-", rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.1, ls=ls, mutation_scale=9,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def linha(ax, xs, ys, cor=MUDO, ls="-"):
    ax.plot(xs, ys, color=cor, lw=1.1, ls=ls, solid_capstyle="butt")


def rotulo(ax, x, y, t, cor=MUDO, ha="center", size=7.8):
    ax.text(x, y, t, ha=ha, va="center", fontsize=size, color=cor, style="italic")


def cadeia(ax, nos, y=30, x0=10, gap=24):
    x, pos = x0, []
    for i, (t, s, k, w) in enumerate(nos):
        caixa(ax, x, y, w, t, s, k)
        pos.append((x, w))
        if i < len(nos) - 1:
            seta(ax, x + w, y + 29, x + w + gap, y + 29)
        x += w + gap
    return pos, x - gap


def salvar(fig, nome):
    fig.savefig(SAIDA / f"{nome}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_pipeline():
    fig, ax = tela(920, 280)
    caixa(ax, 10, 60, 150, "Portadora x", "1 × 128 × 128", "in")
    caixa(ax, 10, 175, 150, "Mensagem m", "1 × 32 × 32 bits", "in")
    caixa(ax, 190, 175, 150, "Espalhar ×4", "nearest → 128²")
    seta(ax, 160, 204, 190, 204)
    caixa(ax, 385, 112, 150, "Codificador E", "gera o resíduo r", "acc")
    seta(ax, 160, 89, 385, 128, rad=-0.15)
    seta(ax, 340, 204, 385, 158, rad=0.2)
    caixa(ax, 570, 112, 160, "Estego x′", "clamp(x + r)", "out")
    seta(ax, 535, 141, 570, 141)
    caixa(ax, 770, 112, 140, "Decodificador D", "logits 128²", "acc")
    seta(ax, 730, 141, 770, 141)
    caixa(ax, 770, 212, 140, "Média 4×4", "m̂ : 32 × 32")
    seta(ax, 840, 170, 840, 212)
    caixa(ax, 560, 4, 150, "Crítico C", "realismo · Fase 2", "adv", h=50)
    caixa(ax, 740, 4, 170, "Esteganalisador S", "detecção · Fase 3", "adv", h=50)
    seta(ax, 630, 112, 630, 54, cor=COR["adv"][1])
    seta(ax, 700, 112, 800, 54, cor=COR["adv"][1], rad=-0.2)
    linha(ax, [85, 85, 540], [60, 29, 29], ls="--")
    seta(ax, 540, 29, 560, 29)
    rotulo(ax, 310, 20, "portadora: exemplo “real” (crítico) · classe 0 (esteganalisador)")
    salvar(fig, "diag_pipeline")


def fig_cod_denso():
    fig, ax = tela(980, 300)
    y = 115
    caixa(ax, 10, y, 100, "x", "1 × 128²", "in")
    caixa(ax, 10, 232, 110, "m espalhada", "1 × 128²", "in")
    caixa(ax, 150, y, 130, "bloco1", "1 → 64", "acc")
    seta(ax, 110, y + 29, 150, y + 29)
    caixa(ax, 330, y, 135, "bloco2", "[a,m] 65 → 64", "acc")
    caixa(ax, 515, y, 145, "bloco3", "[a,b,m] 129 → 64", "acc")
    caixa(ax, 705, y, 160, "para_resíduo", "[a,b,c,m] 193 → 1", "acc")
    caixa(ax, 895, y, 80, "⊕ clamp", "x + r", "out")
    seta(ax, 465, y + 29, 515, y + 29); rotulo(ax, 490, y + 20, "b")
    seta(ax, 660, y + 29, 705, y + 29); rotulo(ax, 682, y + 20, "c")
    seta(ax, 865, y + 29, 895, y + 29); rotulo(ax, 880, y + 20, "r")
    linha(ax, [280, 305, 305, 770], [y + 29, y + 29, 82, 82]); rotulo(ax, 292, y + 20, "a")
    for xx in (397, 587, 770):
        seta(ax, xx, 82, xx, y)
    linha(ax, [430, 430, 800], [y + 58, 197, 197])
    seta(ax, 800, 197, 800, y + 58)
    linha(ax, [120, 745], [261, 261], cor=COR["acc"][1])
    for xx in (360, 550, 745):
        seta(ax, xx, 261, xx, y + 58, cor=COR["acc"][1])
    linha(ax, [60, 60, 935], [y, 32, 32], cor=SKIP, ls="--")
    seta(ax, 935, 32, 935, y, cor=SKIP, ls="--")
    rotulo(ax, 500, 22, "skip global: x′ = clamp(x + r)", cor=SKIP)
    rotulo(ax, 540, 72, "barramento de a (reutilizado por todos os blocos seguintes)")
    rotulo(ax, 440, 281, "mensagem reinjetada em cada estágio", cor=COR["acc"][1])
    salvar(fig, "diag_cod_denso")


def fig_dec_denso():
    fig, ax = tela(830, 190)
    y = 60
    caixa(ax, 10, y, 90, "x′", "1 × 128²", "in")
    caixa(ax, 140, y, 120, "bloco1", "1 → 64", "acc")
    caixa(ax, 300, y, 120, "bloco2", "64 → 64", "acc")
    caixa(ax, 460, y, 130, "bloco3", "[a,b] 128 → 64", "acc")
    caixa(ax, 630, y, 190, "para_logits + média", "[a,b,c] 192 → 1 → 32²", "out")
    for x1, x2 in ((100, 140), (260, 300), (420, 460), (590, 630)):
        seta(ax, x1, y + 29, x2, y + 29)
    linha(ax, [240, 240, 525], [y, 30, 30]); seta(ax, 525, 30, 525, y)
    linha(ax, [250, 250, 700], [y, 20, 20]); seta(ax, 700, 20, 700, y)
    linha(ax, [380, 380, 725], [y + 58, 150, 150]); seta(ax, 725, 150, 725, y + 58)
    rotulo(ax, 390, 12, "a e b alimentam os estágios seguintes (conexões densas)")
    salvar(fig, "diag_dec_denso")


def fig_bloco_res():
    fig, ax = tela(560, 140)
    pos, w = cadeia(ax, [("h", "64 × 128²", "in", 80), ("conv3×3", "+ BN", "acc", 90),
                         ("LReLU", "0,2", "", 70), ("conv3×3", "+ BN", "acc", 90),
                         ("⊕", "h + F(h)", "out", 80)], y=62, gap=22)
    a, b = pos[0][0] + 40, pos[4][0] + 40
    linha(ax, [a, a, b], [62, 22, 22], cor=SKIP, ls="--")
    seta(ax, b, 22, b, 62, cor=SKIP, ls="--")
    rotulo(ax, (a + b) / 2, 12, "atalho identidade", cor=SKIP)
    salvar(fig, "diag_bloco_res")


def fig_cod_res():
    fig, ax = tela(900, 270)
    pos, w = cadeia(ax, [("x", "1 × 128²", "in", 80), ("features", "1 → 64", "acc", 110),
                         ("entrada", "[h,m] 65 → 64", "acc", 140),
                         ("BlocoResidual ×3", "64 → 64", "acc", 160),
                         ("para_resíduo", "64 → 1", "acc", 120), ("⊕ clamp", "x + r", "out", 90)],
                    y=90, gap=26)
    xm = pos[2][0] + pos[2][1] / 2
    caixa(ax, xm - 60, 200, 120, "m espalhada", "1 × 128²", "in")
    seta(ax, xm, 200, xm, 148, cor=COR["acc"][1])
    a, b = pos[0][0] + 40, pos[5][0] + 45
    linha(ax, [a, a, b], [90, 36, 36], cor=SKIP, ls="--")
    seta(ax, b, 36, b, 90, cor=SKIP, ls="--")
    rotulo(ax, (a + b) / 2, 25, "skip global: x′ = clamp(x + r) — igual ao denso", cor=SKIP)
    rotulo(ax, xm + 75, 230, "mensagem injetada uma única vez", cor=COR["acc"][1], ha="left")
    salvar(fig, "diag_cod_res")


def fig_dec_res():
    fig, ax = tela(720, 90)
    cadeia(ax, [("x′", "1 × 128²", "in", 80), ("entrada", "1 → 64", "acc", 100),
                ("BlocoResidual ×3", "64 → 64", "acc", 160), ("para_logits", "64 → 1", "acc", 110),
                ("média 4×4", "logits 32²", "out", 110)], y=16, gap=24)
    salvar(fig, "diag_dec_res")


def fig_critico():
    fig, ax = tela(990, 120)
    pos, w = cadeia(ax, [("x ou x′", "1 × 128²", "in", 85), ("conv4×4 s2", "64 · 64²", "adv", 105),
                         ("conv4×4 s2", "128 · 32² · IN", "adv", 120),
                         ("conv4×4 s2", "256 · 16² · IN", "adv", 120),
                         ("conv4×4 s2", "512 · 8² · IN", "adv", 115), ("GAP", "512", "", 60),
                         ("Linear", "512 → 1", "adv", 85), ("score", "C(·) ∈ ℝ", "out", 80)],
                    y=40, gap=20)
    a = pos[1][0]; b = pos[4][0] + pos[4][1]
    linha(ax, [a, a, b, b], [34, 26, 26, 34])
    rotulo(ax, (a + b) / 2, 15, "cada bloco: resolução ÷ 2, canais × 2 · LeakyReLU(0,2) · 1º bloco sem normalização")
    salvar(fig, "diag_critico")


def fig_srnet():
    fig, ax = tela(1010, 130)
    pos, w = cadeia(ax, [("x ou x′", "1 × 128²", "in", 75), ("Tipo 1 ×2", "64→16 · 128²", "adv", 110),
                         ("Tipo 2 ×5", "16 · 128²", "adv", 95), ("Tipo 3", "16 · 64²", "adv", 75),
                         ("Tipo 3", "64 · 32²", "adv", 75), ("Tipo 3", "128 · 16²", "adv", 80),
                         ("Tipo 3", "256 · 8²", "adv", 75), ("Tipo 4", "512 + GAP", "adv", 90),
                         ("Linear", "512 → 1", "adv", 75), ("logit", "estego?", "out", 65)],
                    y=52, gap=16)
    a = pos[1][0]; b = pos[2][0] + pos[2][1]
    linha(ax, [a, a, b, b], [44, 36, 36, 44]); rotulo(ax, (a + b) / 2, 24, "sem pooling (alta frequência intacta)")
    c = pos[3][0]; d = pos[6][0] + pos[6][1]
    linha(ax, [c, c, d, d], [44, 36, 36, 44]); rotulo(ax, (c + d) / 2, 24, "resolução ÷ 2 por bloco (avg-pool 3×3 s2)")
    salvar(fig, "diag_srnet")


def fig_srnet_tipos():
    fig, ax = tela(1000, 230)
    # Tipo 2
    rotulo(ax, 10, 14, "Tipo 2 — residual sem redução", cor=TINTA, ha="left", size=8.4)
    pos, _ = cadeia(ax, [("h", "", "in", 45), ("conv·BN", "", "adv", 80), ("ReLU", "", "", 55),
                         ("conv·BN", "", "adv", 80), ("⊕", "", "out", 45)], y=70, x0=10, gap=16)
    a, b = pos[0][0] + 22, pos[4][0] + 22
    linha(ax, [a, a, b], [70, 40, 40], cor=SKIP, ls="--"); seta(ax, b, 40, b, 70, cor=SKIP, ls="--")
    # Tipo 3
    rotulo(ax, 440, 14, "Tipo 3 — residual com redução", cor=TINTA, ha="left", size=8.4)
    pos, _ = cadeia(ax, [("h", "", "in", 45), ("conv·BN", "", "adv", 80), ("ReLU", "", "", 55),
                         ("conv·BN", "", "adv", 80), ("avgpool s2", "", "adv", 95), ("⊕", "", "out", 45)],
                    y=70, x0=440, gap=16)
    a = pos[0][0] + 22; b = pos[5][0] + 22
    linha(ax, [a, a], [128, 170], cor=SKIP)
    caixa(ax, a + 60, 160, 150, "conv1×1 s2 · BN", "", "adv", h=30)
    linha(ax, [a, a + 60], [175, 175], cor=SKIP)
    linha(ax, [a + 210, b, b], [175, 175, 128], cor=SKIP)
    seta(ax, b, 140, b, 128, cor=SKIP)
    rotulo(ax, a + 135, 205, "atalho projetado (ajusta canais e resolução)", cor=SKIP)
    salvar(fig, "diag_srnet_tipos")


# ------------------------------------------------------------------ gráficos
def ler(caminho):
    with open(RAIZ / caminho, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return {k: np.array([float(l[k]) for l in linhas]) for k in linhas[0]}


def rotular_fim(ax, x, y, texto, cor, dy=0.0):
    ax.annotate(texto, xy=(x[-1], y[-1]), xytext=(4, dy), textcoords="offset points",
                va="center", fontsize=8, color="#2b2f33")
    ax.plot([x[-1]], [y[-1]], "o", ms=3.5, color=cor)


def fig_varredura():
    d = ler("runs/sweep/metricas_val.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for lam in (1.0, 5.0, 15.0, 40.0):
        m = d["lambda_imagem"] == lam
        ax.plot(d["psnr"][m], d["acuracia_bits"][m], "-", color="#b8c4cc", lw=1, zorder=1)
        ax.plot(d["psnr"][m][-1], d["acuracia_bits"][m][-1], "o", ms=6, color=DENSO, zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"λ_img = {lam:g}", (d["psnr"][m][-1], d["acuracia_bits"][m][-1]),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0.99, color="#8a8f93", lw=0.8, ls=":")
    ax.text(16.3, 0.9903, "alvo 0,99", fontsize=7.5, color="#5a6066", va="bottom")
    ax.set_xlabel("PSNR na validação (dB)"); ax.set_ylabel("acurácia de bits")
    ax.set_xlim(16, 29.5); ax.set_ylim(0.96, 1.002)
    ax.set_title("Varredura de λ_img — 1 bpp, 64², 8 épocas (ponto = época 8; traço = trajetória)",
                 fontsize=8.5, loc="left")
    fig.tight_layout(); salvar(fig, "graf_varredura")


def fig_fase0():
    dn, dr = ler("runs/phase0_bossbase/metricas_val.csv"), ler("runs/phase0_residual/metricas_val.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, k, lim, ttl in ((axs[0], "psnr", (24, 37.5), "PSNR (dB)"), (axs[1], "linf", (0, 0.8), "L∞")):
        ax.plot(dn["epoca"], dn[k], color=DENSO, lw=1.3)
        ax.plot(dr["epoca"], dr[k], color=RESID, lw=1.3)
        ax.set_ylim(*lim); ax.set_title(ttl, fontsize=8.5, loc="left"); ax.set_xlabel("época")
    axs[0].axhline(35, color="#8a8f93", lw=0.8, ls=":")
    axs[0].text(2, 35.2, "35 dB", fontsize=7.5, color="#5a6066", va="bottom")
    rotular_fim(axs[0], dn["epoca"], dn["psnr"], "denso", DENSO, dy=-6)
    rotular_fim(axs[0], dr["epoca"], dr["psnr"], "residual", RESID, dy=6)
    axs[1].legend(handles=[plt.Line2D([], [], color=DENSO, lw=1.5, label="denso"),
                           plt.Line2D([], [], color=RESID, lw=1.5, label="residual")], fontsize=7.5)
    fig.tight_layout(); salvar(fig, "graf_fase0")


def fig_fase2():
    dn, dr = ler("runs/phase2_bossbase/metricas_val.csv"), ler("runs/phase2_residual/metricas_val.csv")
    tn, tr = ler("runs/phase2_bossbase/metricas_treino.csv"), ler("runs/phase2_residual/metricas_treino.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
    axs[0].plot(dn["epoca"], dn["psnr"], color=DENSO, lw=1.3); axs[0].plot(dr["epoca"], dr["psnr"], color=RESID, lw=1.3)
    axs[0].axhline(36.30, color="#8a8f93", lw=0.8, ls=":"); axs[0].set_title("PSNR (dB)", fontsize=8.5, loc="left")
    axs[1].plot(dn["epoca"], dn["linf"], color=DENSO, lw=1.3); axs[1].plot(dr["epoca"], dr["linf"], color=RESID, lw=1.3)
    axs[1].set_ylim(0, 0.45); axs[1].set_title("L∞", fontsize=8.5, loc="left")
    axs[2].plot(tn["epoca"], tn["w_dist"], color=DENSO, lw=1.3); axs[2].plot(tr["epoca"], tr["w_dist"], color=RESID, lw=1.3)
    axs[2].set_ylim(0, 1.15); axs[2].set_title("W (treino)", fontsize=8.5, loc="left")
    for ax in axs: ax.set_xlabel("época")
    axs[0].legend(handles=[plt.Line2D([], [], color=DENSO, lw=1.5, label="denso"),
                           plt.Line2D([], [], color=RESID, lw=1.5, label="residual")], fontsize=7.5, loc="lower right")
    fig.tight_layout(); salvar(fig, "graf_fase2")


def fig_fase3():
    v, t = ler("runs/phase3_bossbase/metricas_val.csv"), ler("runs/phase3_bossbase/metricas_treino.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
    axs[0].plot(v["epoca"], v["auc_srnet"], color=DENSO, lw=1.3)
    axs[0].axhline(0.5, color="#8a8f93", lw=0.8, ls=":"); axs[0].set_ylim(0.4, 1.03)
    axs[0].text(2, 0.52, "acaso", fontsize=7.5, color="#5a6066", va="bottom")
    axs[0].set_title("AUC do laço", fontsize=8.5, loc="left")
    axs[1].plot(v["epoca"], v["psnr"], color=DENSO, lw=1.3)
    axs[1].axhline(35.3, color="#8a8f93", lw=0.8, ls=":"); axs[1].text(61, 35.3, "piso\n35,3", fontsize=7, color="#5a6066", va="center", clip_on=False)
    axs[1].set_title("PSNR (dB)", fontsize=8.5, loc="left")
    axs[2].plot(t["epoca"], t["enganar"], color=RESID, lw=1.3)
    axs[2].plot(t["epoca"], t["srnet_bce"], color=TERC, lw=1.3)
    axs[2].axhline(np.log(2), color="#8a8f93", lw=0.8, ls=":")
    axs[2].set_title("perdas do laço", fontsize=8.5, loc="left")
    rotular_fim(axs[2], t["epoca"], t["enganar"], "enganar", RESID)
    axs[2].annotate("srnet_bce", xy=(t["epoca"][-1], t["srnet_bce"][-1]), xytext=(-58, 24),
                    textcoords="offset points", fontsize=8)
    for ax in axs: ax.set_xlabel("época")
    fig.tight_layout(); salvar(fig, "graf_fase3")


def fig_carga():
    """Resíduo uniforme: carga cheia x um quarto da carga, mesmo lambda (24/09/2026)."""
    cheia = ler("runs/phase3_sonda_lam0.05/metricas_val.csv")
    quarto = ler("runs/phase3_carga_msg16/metricas_val.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
    for ax, k, ttl in ((axs[0], "auc_srnet", "AUC do laço"),
                       (axs[1], "psnr", "PSNR (dB)"),
                       (axs[2], "acuracia_bits", "acurácia de bits")):
        ax.plot(cheia["epoca"], cheia[k], color=DENSO, lw=1.3)
        ax.plot(quarto["epoca"], quarto[k], color=RESID, lw=1.3)
        ax.set_title(ttl, fontsize=8.5, loc="left"); ax.set_xlabel("época")
    axs[0].axhline(0.5, color="#8a8f93", lw=0.8, ls=":"); axs[0].set_ylim(0.45, 1.02)
    axs[0].text(1.2, 0.52, "acaso", fontsize=7.5, color="#5a6066")
    axs[1].axhline(37.27, color="#8a8f93", lw=0.8, ls=":")
    axs[1].text(6.0, 37.45, "alvo 37,27", fontsize=7, color="#5a6066")
    axs[2].axhline(0.99, color="#8a8f93", lw=0.8, ls=":"); axs[2].set_ylim(0.985, 1.001)
    axs[0].legend(handles=[plt.Line2D([], [], color=DENSO, lw=1.5, label="0,0625 bpp"),
                           plt.Line2D([], [], color=RESID, lw=1.5, label="0,0156 bpp")],
                  fontsize=7.5, loc="lower left")
    fig.tight_layout(); salvar(fig, "graf_carga")


def fig_saturacao():
    z = np.linspace(-20, 20, 400)
    perda = 0.5 * (np.logaddexp(0, -z) + np.logaddexp(0, z))
    grad = 1 / (1 + np.exp(-z)) - 0.5
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
    axs[0].plot(z, perda, color=DENSO, lw=1.4); axs[0].set_title("BCE(z; alvo 0,5)", fontsize=8.5, loc="left")
    axs[0].axhline(np.log(2), color="#8a8f93", lw=0.8, ls=":"); axs[0].text(-19, 0.9, "piso ln 2", fontsize=7.5, color="#5a6066")
    axs[1].plot(z, grad, color=RESID, lw=1.4); axs[1].set_title("gradiente ∂/∂z = σ(z) − 0,5", fontsize=8.5, loc="left")
    axs[1].axhline(0.5, color="#8a8f93", lw=0.8, ls=":")
    for ax in axs:
        ax.axvline(18.6, color="#6a4c9c", lw=0.9, ls="--"); ax.set_xlabel("logit z da SRNet para a estego")
    axs[0].annotate("run de 20/08\nz ≈ 18,6 → perda 9,3", xy=(18.6, 9.3), xytext=(-2, 8), fontsize=7.5)
    axs[1].annotate("gradiente já\nsaturado em 0,5", xy=(18.6, 0.5), xytext=(1, 0.05), fontsize=7.5)
    fig.tight_layout(); salvar(fig, "graf_saturacao")


if __name__ == "__main__":
    for f in (fig_pipeline, fig_cod_denso, fig_dec_denso, fig_bloco_res, fig_cod_res, fig_dec_res,
              fig_critico, fig_srnet, fig_srnet_tipos, fig_varredura, fig_fase0, fig_fase2,
              fig_fase3, fig_carga, fig_saturacao):
        f()
    print("figuras em", SAIDA)
