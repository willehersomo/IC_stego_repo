import csv
import importlib.util
import pathlib

import matplotlib.pyplot as plt
import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
REPO = AQUI.parents[1]
BASE_FIG = AQUI / "base_figuras.py"
RESUMOS = AQUI.parent / "saida"          # CSVs gravados por reproducao/resumir.py

spec = importlib.util.spec_from_file_location("gf", BASE_FIG)
gf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gf)
SAIDA = AQUI / "saida"
SAIDA.mkdir(exist_ok=True)
gf.SAIDA = SAIDA
gf.RAIZ = REPO

caixa, seta, linha, rotulo, salvar, tela, COR = gf.caixa, gf.seta, gf.linha, gf.rotulo, gf.salvar, gf.tela, gf.COR
DENSO, RESID, TERC, SKIP = gf.DENSO, gf.RESID, gf.TERC, gf.SKIP
CINZA = "#8a8f93"


def fig_fase30():
    fig, ax = tela(1010, 360)
    caixa(ax, 10, 120, 120, "Portadora x", "1 × 128²", "in")
    caixa(ax, 175, 30, 150, "HILL", "p_HILL (0,4 bpp)", "")
    caixa(ax, 175, 210, 150, "Rede residual", "6 blocos · 64 canais", "acc")
    seta(ax, 130, 140, 175, 59, rad=0.15)
    seta(ax, 130, 160, 175, 239, rad=-0.15)
    caixa(ax, 370, 30, 140, "logit(2·p_HILL)", "", "")
    seta(ax, 325, 59, 370, 59)
    caixa(ax, 555, 120, 90, "⊕", "logit + z", "acc")
    seta(ax, 510, 59, 600, 120, rad=-0.15)
    seta(ax, 325, 239, 600, 178, rad=0.15)
    rotulo(ax, 460, 205, "correção z (≈ 0 no início)", cor=COR["acc"][1])
    caixa(ax, 690, 120, 130, "Mapa p", "½·σ(·) ∈ (0; ½)", "out")
    seta(ax, 645, 149, 690, 149)
    caixa(ax, 690, 10, 130, "Capacidade", "H(p) = 0,4·N bits", "", h=50)
    seta(ax, 755, 120, 755, 60, cor=CINZA, ls="--")
    caixa(ax, 865, 120, 135, "double-tanh", "estego suave", "acc")
    seta(ax, 820, 149, 865, 149)
    caixa(ax, 865, 225, 135, "Esteganalisador", "SRNet · BN · BCE", "adv")
    caixa(ax, 865, 300, 135, "Crítico W", "SRNet afim · WGAN-GP", "adv", h=52)
    seta(ax, 932, 178, 932, 225, cor=COR["adv"][1])
    linha(ax, [1000, 1006, 1006], [149, 149, 326], cor=COR["adv"][1])
    seta(ax, 1006, 326, 1000, 326, cor=COR["adv"][1])
    caixa(ax, 175, 300, 165, "custo ρ = ln(2/p − 2)", "", "", h=52)
    caixa(ax, 385, 300, 150, "STC / simulador", "carga do teste", "acc", h=52)
    caixa(ax, 580, 300, 130, "Estego ±1", "x + δ, δ ∈ {−1,0,1}", "out", h=52)
    linha(ax, [755, 755], [178, 280], cor=CINZA, ls="--")
    linha(ax, [755, 257], [280, 280], cor=CINZA, ls="--")
    seta(ax, 257, 280, 257, 300, cor=CINZA, ls="--")
    seta(ax, 340, 326, 385, 326)
    seta(ax, 535, 326, 580, 326)
    rotulo(ax, 470, 270, "uso (fora do treino)", cor=CINZA)
    rotulo(ax, 932, 205, "laço de treino", cor=COR["adv"][1])
    salvar(fig, "diag_fase30")


def fig_fase30_critico():
    cargas = np.array([0.4, 0.2, 0.1, 0.0625])
    hill = [0.877, 0.758, 0.634, 0.607]
    unif = [0.747, 0.583, 0.530, 0.516]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax = axs[0]
    ax.plot(cargas, hill, "o-", color=DENSO, lw=1.3, ms=3.5, label="HILL")
    ax.plot(cargas, unif, "o-", color=RESID, lw=1.3, ms=3.5, label="±1 uniforme")
    ax.axhline(0.5, color=CINZA, lw=0.8, ls=":")
    ax.text(0.37, 0.505, "acaso", fontsize=7.5, color="#5a6066", va="bottom")
    ax.set_xscale("log"); ax.set_xticks(cargas); ax.set_xticklabels(["0,4", "0,2", "0,1", "0,0625"])
    ax.minorticks_off(); ax.invert_xaxis(); ax.set_ylim(0.45, 0.92)
    ax.set_xlabel("carga (bpp)"); ax.set_title("(a) SRNet + BCE, currículo", fontsize=8.5, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axs[1]
    rot = ["BCE\n(antes)", "WGAN-GP\nlivre", "WGAN-GP\ncongelado"]
    h = [0.877, 0.545, 0.551]
    u = [0.747, 0.53, 0.53]
    x = np.arange(3)
    ax.bar(x - 0.18, h, 0.34, color=DENSO, label="HILL")
    ax.bar(x + 0.18, u, 0.34, color=RESID, label="±1 uniforme")
    for i in range(3):
        ax.text(x[i] - 0.18, h[i] + 0.01, f"{h[i]:.3f}".replace(".", ","), ha="center", fontsize=6.8)
        ax.text(x[i] + 0.18, u[i] + 0.01, ("≈" + f"{u[i]:.2f}" if i else f"{u[i]:.3f}").replace(".", ","),
                ha="center", fontsize=6.8)
    ax.axhline(0.5, color=CINZA, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(rot, fontsize=7.5); ax.set_ylim(0.45, 0.95)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) mesmo detector após 6 épocas de WGAN-GP", fontsize=8.5, loc="left")
    for a in axs:
        a.set_ylabel("AUC")
    fig.tight_layout(); salvar(fig, "graf_fase30_critico")


def fig_fase30_bracos():
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    x = np.arange(2)
    hib = [0.055, 0.013]
    so = [0.044, 0.006]
    ax.bar(x - 0.18, hib, 0.34, color=DENSO, label="híbrido (λ_W = 0,1)")
    ax.bar(x + 0.18, so, 0.34, color=TERC, label="só BCE (λ_W = 0)")
    ax.errorbar([-0.18, 0.18], [0.055, 0.044], yerr=[0.007, 0.007], fmt="none", ecolor="#2b2f33",
                elinewidth=0.8, capsize=2.5)
    for xi, v in zip(list(x - 0.18) + list(x + 0.18), hib + so):
        ax.text(xi, v + (0.009 if v > 0.02 else 0.002), f"+{v:.3f}".replace(".", ","), ha="center",
                fontsize=6.8, va="bottom")
    ax.axhline(0.02, color=CINZA, lw=0.8, ls=":")
    ax.text(1.42, 0.021, "margem 0,02", fontsize=7, color="#5a6066", ha="right", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(["BOSSBase (cinza)", "DIV2K (RGB)"])
    ax.set_ylabel("AUC(HILL) − AUC(braço)"); ax.set_ylim(0, 0.078)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.2, loc="upper right")
    fig.tight_layout(); salvar(fig, "graf_fase30_bracos")


def _virgula(ax, x=True, y=True):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if x:
        ax.xaxis.set_major_formatter(f)
    if y:
        ax.yaxis.set_major_formatter(f)


def _arred(x):
    from decimal import ROUND_HALF_UP, Decimal
    return Decimal(f"{x:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def _v(x):
    return f"{_arred(x):+}".replace(".", ",").replace("-", "−")


def _p(x):
    return f"{_arred(x)}".replace(".", ",")


def _ler_resumo(rodada):
    caminho = RESUMOS / f"resumo_{rodada}.csv"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe: rode antes  python reproducao/resumir.py")
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _celula(rodada, bpp, detector="srnet_cur", hill="HILL", hib="hibrido", par=None):
    linhas = _ler_resumo(rodada)

    def achar(metodo):
        for l in linhas:
            if l["metodo"] == metodo and abs(float(l["bpp"]) - bpp) < 1e-9 and l["detector"] == detector:
                return l
        raise KeyError((rodada, metodo, bpp, detector))
    h, b = achar(hill), achar(hib)
    d = achar(par) if par else b
    return float(h["pe_media"]), float(b["pe_media"]), float(d["delta_pe"]), float(d["ic_baixo"]), float(d["ic_alto"])


def linhas_floresta():
    """(rótulo, P_E HILL, P_E híbrido, ΔP_E, IC baixo, IC alto, grupo) de cada condição fora do laço."""
    stc = dict(hill="HILL_stc", hib="hibrido_stc", par="hibrido_stc-HILL_stc")
    especs = [
        ("BOSS 128 · SRNet 20 ép. · 0,4", "boss", 0.4, {}, "boss"),
        ("BOSS 128 · SRNet 20 ép. · 0,2", "boss", 0.2, {}, "boss"),
        ("BOSS 128 · EfficientNet · 0,4", "boss", 0.4, {"detector": "effnet"}, "boss"),
        ("BOSS 128 · EfficientNet · 0,2", "boss", 0.2, {"detector": "effnet"}, "boss"),
        ("BOSS 128 · SRNet 60 ép. · 0,4", "boss_longo60", 0.4, {}, "boss"),
        ("BOSS 128 · SRNet 60 ép. · 0,2", "boss_longo60", 0.2, {}, "boss"),
        ("BOSS 256 · SRNet 60 ép. · 0,4", "boss_t256_longo60", 0.4, {}, "boss"),
        ("BOSS 256 · SRNet 60 ép. · 0,2", "boss_t256_longo60", 0.2, {}, "boss"),
        ("BOSS 256 · SRNet 60 ép. · 0,0625", "boss_t256_longo60", 0.0625, {}, "boss"),
        ("BOSS 128 · STC real · 0,4", "boss_stc", 0.4, stc, "stc"),
        ("DIV2K 128 · SRNet 60 ép. · 0,4", "7b_longo60", 0.4, {}, "div"),
        ("DIV2K 128 · SRNet 60 ép. · 0,2", "7b_longo60", 0.2, {}, "div"),
        ("DIV2K 256 · SRNet 60 ép. · 0,4", "7c_longo60", 0.4, {}, "div"),
        ("DIV2K 256 · SRNet 60 ép. · 0,2", "7c_longo60", 0.2, {}, "div"),
        ("DIV2K 128 · STC real · 0,4", "7b_stc", 0.4, stc, "stc"),
    ]
    return [(rot, *_celula(r, b, **kw), g) for rot, r, b, kw, g in especs]



def fig_floresta(com_stc=True):
    """Gráfico de floresta (Figura 7 do artigo), a partir dos CSVs de reproducao/resumir.py.

    com_stc=False tira as linhas de STC real (versão para apresentação).

    Cada linha: P_E do HILL (círculo vazado) e do híbrido (cheio); a barra é o IC 95% do ΔP_E
    pareado, centrado no P_E do híbrido (P_E(híbrido) + [lo − Δ; hi − Δ]).
    """
    linhas = linhas_floresta()
    if not com_stc:
        linhas = [l for l in linhas if l[6] != "stc"]
    grupos = ("boss", "div", "stc") if com_stc else ("boss", "div")
    cor = {"boss": DENSO, "div": RESID, "stc": TERC}
    fig, ax = plt.subplots(figsize=(7.0, 4.4 if com_stc else 3.8))
    y = np.arange(len(linhas))[::-1]
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yi, (rot, h, b, m, lo, hi, g) in zip(y, linhas):
        ax.plot([h, b], [yi, yi], color=CINZA, lw=0.8, zorder=1)
        ax.plot([b + lo - m, b + hi - m], [yi, yi], color=cor[g], lw=1.6, zorder=2)
        ax.plot(h, yi, "o", mfc="white", mec="#5a6066", mew=1.0, ms=4.2, zorder=3)
        ax.plot(b, yi, "o", color=cor[g], ms=4.2, zorder=3)
        ax.text(1.02, yi, f"{_p(h)} → {_p(b)}   {_v(m)} [{_v(lo)}; {_v(hi)}]",
                transform=tr, fontsize=6.6, va="center", color="#2b2f33")
    ax.text(1.02, y[0] + 0.9, "HILL → híbrido    ΔP_E [IC 95%]", transform=tr, fontsize=6.6,
            va="center", color="#5a6066", fontweight="bold")
    ax.axvline(0.5, color=CINZA, lw=0.8, ls=":")
    ax.text(0.497, y[0] + 0.9, "acaso", fontsize=6.5, color="#5a6066", ha="right", va="center")
    ax.set_yticks(y); ax.set_yticklabels([l[0] for l in linhas], fontsize=7.2)
    ax.set_ylim(y[-1] - 1.0, y[0] + 1.3)
    ax.set_xlim(0, 0.52); ax.set_xlabel("P_E (SRNet ou EfficientNet; 0,5 = indetectável)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    nomes = {"boss": "híbrido · BOSSBase (cinza)", "div": "híbrido · DIV2K (RGB)", "stc": "híbrido · STC real"}
    alcas = [Line2D([], [], ls="", marker="o", mfc="white", mec="#5a6066", mew=1.0, ms=4.2)]
    alcas += [Line2D([], [], color=cor[g], marker="o", lw=1.6, ms=4.2) for g in grupos]
    ax.legend(alcas, ["HILL"] + [nomes[g] for g in grupos], fontsize=6.8, loc="lower right")
    _virgula(ax, y=False)
    fig.tight_layout()
    nome = "graf_floresta" if com_stc else "graf_floresta_sem_stc"
    fig.savefig(SAIDA / f"{nome}.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    salvar(fig, nome)


def fig_baselines():
    met = ["LSB subst.", "±1 uniforme", "custo do zero", "S-UNIWARD", "HILL", "híbrido"]
    srnet = {0.4: [0.017, 0.046, 0.107, 0.153, 0.186, 0.263], 0.2: [0.029, 0.089, 0.183, 0.267, 0.296, 0.378]}
    eff = {0.4: [None, 0.061, 0.128, 0.218, 0.243, 0.307], 0.2: [None, 0.113, 0.217, 0.371, 0.367, 0.438]}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    x = np.arange(len(met))
    for ax, (nome, d) in zip(axs, (("(a) SRNet, 60 épocas, 2 sementes", srnet),
                                   ("(b) EfficientNet-B0, 20 épocas, 3 sementes", eff))):
        for b, c, mk in ((0.4, DENSO, "o"), (0.2, RESID, "s")):
            xs = [xi for xi, v in zip(x, d[b]) if v is not None]
            vs = [v for v in d[b] if v is not None]
            ax.plot(xs, vs, mk + "-", color=c, lw=1.1, ms=4, label=f"{b:g} bpp".replace(".", ","))
        ax.axhline(0.5, color=CINZA, lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(met, rotation=35, ha="right", fontsize=7.2)
        ax.set_title(nome, fontsize=8.5, loc="left"); ax.set_ylim(0, 0.52)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("P_E (0,5 = indetectável)")
    axs[0].legend(fontsize=7.2, loc="upper left")
    _virgula(axs[0], x=False)
    fig.tight_layout(); salvar(fig, "graf_baselines")


def fig_psnr_pe():
    pts = [("LSB subst.", 55.12, 0.017), ("±1 uniforme", 60.15, 0.046), ("custo do zero", 59.32, 0.107),
           ("S-UNIWARD", 59.47, 0.153), ("HILL", 58.79, 0.186), ("híbrido", 58.76, 0.263),
           ("STEGS2GAN*", 38.24, 0.0), ("denso*", 36.28, 0.0)]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for n, ps, pe in pts:
        c = TERC if n.endswith("*") else (DENSO if n == "híbrido" else RESID)
        ax.plot(ps, pe, "o", color=c, ms=4.5)
        dx, ha = (0.6, "left") if n not in ("HILL", "denso*") else (-0.6, "right")
        dy = {"S-UNIWARD": 0.012, "custo do zero": -0.012, "HILL": 0.0, "híbrido": 0.0}.get(n, 0.0)
        ax.text(ps + dx, pe + dy, n, fontsize=6.8, va="center", ha=ha)
    ax.set_xlabel("PSNR (dB)"); ax.set_ylabel("P_E (SRNet)")
    ax.set_ylim(-0.02, 0.3); ax.set_xlim(30, 64)
    _virgula(ax)
    ax.text(30.5, 0.285, "* ocultação profunda a 0,0625 bpp; demais a 0,4 bpp", fontsize=6.5, color="#5a6066")
    fig.tight_layout(); salvar(fig, "graf_psnr_pe")


if __name__ == "__main__":
    import runpy
    import sys

    import diagramas
    diagramas.SAIDA = SAIDA
    for f in (diagramas.diag_pipeline, diagramas.diag_cod_res, diagramas.diag_fase30,
              gf.fig_fase2, gf.fig_carga, fig_fase30_critico):
        f()
    fig_floresta(True)
    fig_floresta(False)
    for script in ("fig_psnr_pe_cargas.py", "fig_mapas_custo.py", "fig_cobertura_stego.py"):
        sys.argv = [script]
        runpy.run_path(str(AQUI / script), run_name="__main__")
    print("figuras em", SAIDA)
