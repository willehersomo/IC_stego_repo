"""Cobertura | mapa p do híbrido | stego final | alterações (stego - cobertura), a 0,4 bpp.

Usa os mapas crus salvos pelo caderno da Fig. 8/9 (estado final do híbrido; alterações sorteadas
pelo simulador com a mesma semente). Funciona com mapas_custo.npz (BOSSBase, cinza) e
mapas_custo_rgb.npz (DIV2K, cor).
Uso: python fig_cobertura_stego.py            (as duas versões, a partir de dados/)
     python fig_cobertura_stego.py <npz> <saida_sem_ext>
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

AQUI = pathlib.Path(__file__).resolve().parent
if len(sys.argv) == 3:
    TRABALHOS = [(sys.argv[1], sys.argv[2])]
else:   # sem argumentos: gera as duas versões a partir de dados/
    TRABALHOS = [(AQUI / "dados" / "mapas_custo.npz", AQUI / "saida" / "fig_cobertura_mapa_stego"),
                 (AQUI / "dados" / "mapas_custo_rgb.npz", AQUI / "saida" / "fig_cobertura_mapa_stego_div2k")]


def gerar(npz, saida):
    d = np.load(npz, allow_pickle=False)
    capa, p, alt = d["capa"], d["p_hibrido"], d["alt_hibrido"]
    cor = capa.ndim == 4                                   # (n, 3, H, W) no DIV2K
    stego = np.clip(capa + alt, 0, 255)
    nomes = ["plana", "média", "texturizada"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axs = plt.subplots(3, 4, figsize=(9.2, 7.2), constrained_layout=True)
    cmap_alt = ListedColormap(["#2b6cb0", "#ffffff", "#c53030"])   # -1 azul, 0 branco, +1 vermelho

    if cor:
        titulos = ["Cobertura", "Mapa de probabilidade p\n(híbrido, média RGB)", "Imagem stego final",
                   "Alterações (stego − cobertura)\ncor = canal alterado · branco = 3"]
    else:
        titulos = ["Cobertura", "Mapa de probabilidade p\n(híbrido)", "Imagem stego final",
                   "Alterações (stego − cobertura)\nvermelho +1 · azul −1"]


    def rgb(x):
        return np.transpose(x, (1, 2, 0)).astype(np.uint8)


    for i in range(3):
        dif = stego[i] - capa[i]
        mse = np.mean(dif ** 2)
        psnr = 10 * np.log10(255 ** 2 / mse) if mse else np.inf
        if cor:
            axs[i, 0].imshow(rgb(capa[i]), interpolation="nearest")
            im_p = axs[i, 1].imshow(p[i].mean(0), cmap="magma", vmin=0, vmax=0.5, interpolation="nearest")
            axs[i, 2].imshow(rgb(stego[i]), interpolation="nearest")
            axs[i, 3].imshow(rgb((dif != 0) * 255.0), interpolation="nearest")
            rodape = f"{np.mean(dif != 0):.2%} dos valores R/G/B alterados"
        else:
            axs[i, 0].imshow(capa[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            im_p = axs[i, 1].imshow(p[i], cmap="magma", vmin=0, vmax=0.5, interpolation="nearest")
            axs[i, 2].imshow(stego[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axs[i, 3].imshow(dif, cmap=cmap_alt, vmin=-1, vmax=1, interpolation="nearest")
            rodape = f"{np.mean(dif != 0):.2%} dos pixels alterados"
        axs[i, 0].set_ylabel(nomes[i], fontsize=10)
        axs[i, 2].set_xlabel(f"PSNR {psnr:.2f} dB".replace(".", ","), fontsize=8.5)
        axs[i, 3].set_xlabel(rodape.replace(".", ","), fontsize=8.5)
        for j, ax in enumerate(axs[i]):
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titulos[j], fontsize=9.5)
            for s in ax.spines.values():
                s.set_color("#999999")

    cb = fig.colorbar(im_p, ax=axs[:, 1], location="bottom", shrink=0.9, pad=0.01, aspect=25)
    cb.set_label("probabilidade de alterar o pixel (0 a 0,5)", fontsize=8)
    cb.set_ticks([0, 0.25, 0.5], labels=["0", "0,25", "0,5"])
    for ext in ("png", "pdf"):
        fig.savefig(f"{saida}.{ext}", dpi=200)
    print("gravado", saida)


for npz, saida in TRABALHOS:
    gerar(npz, saida)
