"""Fig. 8 (mapas de custo, BOSSBase) com o resíduo do gerador DENSO da Fase 2 na última coluna.

A figura original (caderno gerar_caderno_mapas_custo, no Colab) trazia o resíduo do STEGS2GAN.
Este script reaproveita os mapas crus de dados/mapas_custo.npz e calcula só o resíduo do denso,
nas mesmas 3 imagens, a 0,0625 bpp e com a mesma semente (7) do caderno.

1ª execução: precisa do checkpoint runs/phase2_bossbase/ckpt_best.pt e de torch; grava
dados/residuo_denso.npz. Depois disso só lê os .npz.
Uso: python fig_mapas_custo.py
"""
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

AQUI = pathlib.Path(__file__).resolve().parent
REPO = AQUI.parents[1]
MAPAS = AQUI / "dados" / "mapas_custo.npz"
RESID = AQUI / "dados" / "residuo_denso.npz"
CKPT_DENSO = REPO / "runs" / "phase2_bossbase" / "ckpt_best.pt"
SEMENTE = 7

d = np.load(MAPAS, allow_pickle=False)
X, PH, PB, PU, DH, DB = (d[k] for k in ("capa", "p_hill", "p_hibrido", "p_zero", "alt_hill", "alt_hibrido"))
bpp_prof = float(d["bpp_profundo"])

if not RESID.exists():
    import torch
    sys.path.insert(0, str(REPO / "modelo"))
    import fase46_baselines as f46
    metodo = {"nome": "denso", "tipo": "profundo", "ckpt": str(CKPT_DENSO), "arquitetura": "denso"}
    x = torch.as_tensor(X, dtype=torch.float64)[:, None]            # (3, 1, 128, 128), 0..255
    est = {}
    y = f46.estego_profundo(metodo, x, bpp_prof, torch.Generator().manual_seed(SEMENTE), est)
    r = (y - x).abs()[:, 0].numpy()
    print(f"denso a {bpp_prof:g} bpp: acurácia de bits {est['acertos'] / est['bits']:.4f}, "
          f"taxa {(r > 0).mean():.2%}, |resíduo| médio {r.mean():.2f}")
    np.savez_compressed(RESID, resid_denso=r, bpp=bpp_prof, semente=SEMENTE,
                        acuracia_bits=est["acertos"] / est["bits"])
R = np.load(RESID)["resid_denso"]

RAZAO = np.log10(np.clip(PB, 1e-6, None) / np.clip(PH, 1e-6, None))
ROTULOS = ["plana", "média", "texturizada"]
colunas = ["capa", "p HILL", "p híbrido", "log$_{10}$(p híbrido / p HILL)", "alterações HILL",
           "alterações híbrido", "p custo do zero", "|resíduo| denso (Fase 2)\n(0,0625 bpp)"]
fig, eixos = plt.subplots(3, len(colunas), figsize=(2.0 * len(colunas), 2.15 * 3), squeeze=False)
for i in range(3):
    vmax = np.percentile(np.stack([PH[i], PB[i], PU[i]]), 99.5)
    paineis = [(X[i], dict(cmap="gray", vmin=0, vmax=255)),
               (PH[i], dict(cmap="magma", vmin=0, vmax=vmax)),
               (PB[i], dict(cmap="magma", vmin=0, vmax=vmax)),
               (np.clip(RAZAO[i], -2, 2), dict(cmap="RdBu_r", norm=TwoSlopeNorm(0, -2, 2))),
               (DH[i], dict(cmap="bwr", vmin=-1, vmax=1)),
               (DB[i], dict(cmap="bwr", vmin=-1, vmax=1)),
               (PU[i], dict(cmap="magma", vmin=0, vmax=vmax)),
               (R[i], dict(cmap="magma", vmin=0, vmax=max(np.percentile(R[i], 99), 1)))]
    for j, (img, kw) in enumerate(paineis):
        ax = eixos[i, j]
        im = ax.imshow(img, interpolation="nearest", **kw)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(colunas[j], fontsize=8)
        if j == 0:
            ax.set_ylabel(ROTULOS[i], fontsize=9)
        if j == 3 and i == 2:
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04, ticks=[-2, 0, 2])
plt.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(AQUI / "saida" / f"mapas_custo_denso.{ext}", dpi=300, bbox_inches="tight")
print("gravado", AQUI / "saida" / "mapas_custo_denso")
