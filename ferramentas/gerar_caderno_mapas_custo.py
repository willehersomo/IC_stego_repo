import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import MODULOS, RAIZ, code, md
from gerar_caderno_fase46_baselines import DRIVE

INTRO = r"""
# Figura de mapas de custo (artigo, Seção 5)
Sem treino: carrega o `hibrido`, o `utgan` e o gerador residual (STEGS2GAN) e desenha, para 3 imagens de teste do
BOSS 128 (plana, média e texturizada, escolhidas pela textura):

capa | p HILL | p híbrido | log₁₀(p_híbrido / p_HILL) | alterações HILL | alterações híbrido | p custo do zero | |resíduo| STEGS2GAN

- p = probabilidade de alteração no embutimento ótimo a 0,4 bpp (mesmo λ calibrado que o simulador e o STC usam).
- Alterações: ±1 sorteados pelo simulador com a mesma semente para os dois métodos.
- Resíduo do STEGS2GAN a 0,0625 bpp, a carga em que ele foi treinado.

**Roda em CPU** (Ambiente de execução → CPU): não gasta GPU e pode rodar junto com outro caderno.
Saída no Drive em `IC_stego/figuras/`: `mapas_custo.pdf`, `.png` e `.npz` (mapas crus, para refazer o estilo no PC).
No fim, a versão **colorida** (DIV2K 7b, RGB, `hibrido` do DIV2K): `mapas_custo_rgb.pdf`, `.png` e `.npz`. Ela recorta o
DIV2K (do Drive, ou baixa) e leva alguns minutos a mais.
"""

CONFIG = r"""
BPP = 0.4
BPP_PROFUNDO = 0.0625
IDS = None
SEMENTE = 7
FAZER_COR = True
IDS_COR = None
"""

PIP = r"""
import torch
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('dispositivo:', DEV)
"""

DADOS = r"""
import glob, importlib
import numpy as np
import fase0_codificador_decodificador as base
import fase30_custo_wgan as f30
import fase40_pe as f40
import fase46_baselines as f46
importlib.reload(f30); importlib.reload(f40); importlib.reload(f46)
origem = os.path.join(PASTA_DADOS_BASE, 'BOSSbase_1.01')
assert glob.glob(os.path.join(origem, '*.pgm')), f'BOSSBase não encontrado em {origem}'
cam, _, _, idx_te = f40.dividir(dict(f40.CONFIG, pasta_dados=origem))
ds = base.DatasetImagens([cam[i] for i in idx_te], 1, 128, treino=False)
todas = torch.stack([torch.round(ds[i] * 255.0) for i in range(len(ds))]).double()
kb = torch.tensor([[-1., 2., -1.], [2., -4., 2.], [-1., 2., -1.]], dtype=torch.float64).view(1, 1, 3, 3)
textura = torch.nn.functional.conv2d(todas, kb, padding=1).abs().mean((1, 2, 3))
if IDS is None:
    ordem = textura.argsort()
    IDS = [int(ordem[int(q * (len(ordem) - 1))]) for q in (0.1, 0.5, 0.9)]
ROTULOS = ['plana', 'média', 'texturizada'] if len(IDS) == 3 else [f'teste {i}' for i in IDS]
x = todas[IDS].to(DEV)
N = x[0].numel()
print('imagens de teste:', IDS, '| textura média:', [round(float(textura[i]), 2) for i in IDS])
"""

MAPAS = r"""
CKPT_UT = os.path.join(ESPELHO_30, 'utgan', 'ckpt_last.pt')
assert os.path.exists(CKPT_UT), f'gerador UT-GAN não encontrado em {CKPT_UT}: PARE'

@torch.no_grad()
def p_de_rho(rp, rm):
    pp, pm = f30.achar_lambda(rp, rm, BPP * N)
    return pp, pm

@torch.no_grad()
def rho_gerador(ckpt):
    g = f30.carregar_gerador(ckpt, DEV)
    with f30.p_hill_em(torch.float64):
        rho = f30.custo(f30.mapa_p(g, x.float()))
    rho = torch.where((x <= 0) | (x >= 255), torch.full_like(rho, f30.CUSTO_MOLHADO), rho)
    return rho, rho

def alteracoes(rp, rm):
    return f30.simular_embutimento(x, rp, rm, BPP * N, torch.Generator().manual_seed(SEMENTE))

rH = f30.custo_hill(x)
rB = rho_gerador(CKPT_HIB)
rU = rho_gerador(CKPT_UT)
pH, pB, pU = (sum(p_de_rho(*r)) for r in (rH, rB, rU))
dH, dB = alteracoes(*rH), alteracoes(*rB)

prof = next((m for m in PROFUNDOS if m['nome'] == 'stegs2gan'), None)
if prof:
    est = {}
    y = f46.estego_profundo(prof, x, BPP_PROFUNDO, torch.Generator().manual_seed(SEMENTE), est)
    resid = (y - x).abs()
    print(f"STEGS2GAN a {BPP_PROFUNDO:g}: acurácia de bits {est['acertos'] / est['bits']:.4f}, "
          f"taxa {(resid > 0).double().mean():.2%}")
else:
    resid = None
    print('sem ckpt do STEGS2GAN: coluna do resíduo fica de fora')

liso = rH[0] >= rH[0].flatten(1).quantile(0.75, dim=1).view(-1, 1, 1, 1)
for i, r in enumerate(ROTULOS):
    linha = [f'{r:12s}']
    for nome, d in (('HILL', dH), ('híbrido', dB)):
        m = d[i] != 0
        linha.append(f'{nome}: taxa {m.double().mean():.2%}, {(m & liso[i]).sum() / m.sum().clamp_min(1):.1%} '
                     f'das alterações no quartil mais liso')
    linha.append(f'custo do zero: taxa esperada {pU[i].mean():.2%}')
    print(' | '.join(linha))
"""

FIGURA = r"""
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
cpu = lambda t: t.detach().double().cpu().numpy()[:, 0]
X, PH, PB, PU, DH, DB = map(cpu, (x, pH, pB, pU, dH, dB))
RAZAO = np.log10(np.clip(PB, 1e-6, None) / np.clip(PH, 1e-6, None))
R = cpu(resid) if resid is not None else None

colunas = ['capa', 'p HILL', 'p híbrido', 'log$_{10}$(p híbrido / p HILL)', 'alterações HILL',
           'alterações híbrido', 'p custo do zero'] + (['|resíduo| STEGS2GAN\n(0,0625 bpp)'] if R is not None else [])
fig, eixos = plt.subplots(len(IDS), len(colunas), figsize=(2.0 * len(colunas), 2.15 * len(IDS)), squeeze=False)
for i in range(len(IDS)):
    vmax = np.percentile(np.stack([PH[i], PB[i], PU[i]]), 99.5)
    paineis = [(X[i], dict(cmap='gray', vmin=0, vmax=255)),
               (PH[i], dict(cmap='magma', vmin=0, vmax=vmax)),
               (PB[i], dict(cmap='magma', vmin=0, vmax=vmax)),
               (np.clip(RAZAO[i], -2, 2), dict(cmap='RdBu_r', norm=TwoSlopeNorm(0, -2, 2))),
               (DH[i], dict(cmap='bwr', vmin=-1, vmax=1)),
               (DB[i], dict(cmap='bwr', vmin=-1, vmax=1)),
               (PU[i], dict(cmap='magma', vmin=0, vmax=vmax))]
    if R is not None:
        paineis.append((R[i], dict(cmap='magma', vmin=0, vmax=max(np.percentile(R[i], 99), 1))))
    for j, (img, kw) in enumerate(paineis):
        ax = eixos[i, j]
        im = ax.imshow(img, interpolation='nearest', **kw)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(colunas[j], fontsize=8)
        if j == 0:
            ax.set_ylabel(ROTULOS[i], fontsize=9)
        if j == 3 and i == len(IDS) - 1:
            fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.04, ticks=[-2, 0, 2])
plt.tight_layout()
DESTINO = os.path.join(BASE, 'figuras')
os.makedirs(DESTINO, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(DESTINO, f'mapas_custo.{ext}'), dpi=300, bbox_inches='tight')
np.savez_compressed(os.path.join(DESTINO, 'mapas_custo.npz'), ids=np.array(IDS), capa=X, p_hill=PH, p_hibrido=PB,
                    p_zero=PU, alt_hill=DH, alt_hibrido=DB, resid_stegs2gan=R if R is not None else np.zeros(0),
                    bpp=BPP, bpp_profundo=BPP_PROFUNDO)
print('gravado em', DESTINO)
plt.show()
"""


COR_DADOS = r"""
if FAZER_COR:
    import shutil, subprocess
    CKPT_HIB_COR = os.path.join(PASTA_SAIDA_BASE, 'phase30', '7b', 'hibrido', 'hibrido', 'ckpt_last.pt')
    assert os.path.exists(CKPT_HIB_COR), f'ckpt do hibrido do DIV2K não encontrado em {CKPT_HIB_COR}: PARE'
    PASTA_FONTES = '/content/fontes'
    os.makedirs(PASTA_FONTES, exist_ok=True)
    nome_zip, url = 'DIV2K_train_HR.zip', 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip'
    local = os.path.join(PASTA_FONTES, 'DIV2K_train_HR')
    no_drive_pasta = os.path.join(PASTA_DADOS_BASE, 'DIV2K_train_HR')
    no_drive_zip = os.path.join(PASTA_DADOS_BASE, nome_zip)
    if os.path.isdir(local) and len(os.listdir(local)) > 100:
        pass
    elif os.path.isdir(no_drive_pasta) and len(os.listdir(no_drive_pasta)) > 100:
        shutil.copytree(no_drive_pasta, local, dirs_exist_ok=True)
    else:
        zip_local = os.path.join('/content', nome_zip)
        if os.path.exists(no_drive_zip):
            shutil.copy(no_drive_zip, zip_local)
        else:
            subprocess.run(['wget', '-q', '--show-progress', '-O', zip_local, url], check=True)
        subprocess.run(['unzip', '-q', '-o', zip_local, '-d', PASTA_FONTES], check=True)
        os.remove(zip_local)
    PASTA_COR, P_COR = f30.preparar('7b', PASTA_FONTES, '/content/datasets')
    cam_c, _, _, idx_te_c = f40.dividir(dict(f40.CONFIG, pasta_dados=PASTA_COR))
    ds_c = base.DatasetImagens([cam_c[i] for i in idx_te_c], P_COR['canais'], P_COR['tamanho'], treino=False)
    todas_c = torch.stack([torch.round(ds_c[i] * 255.0) for i in range(len(ds_c))]).double()
    cinza = todas_c.mean(1, keepdim=True)
    textura_c = torch.nn.functional.conv2d(cinza, kb, padding=1).abs().mean((1, 2, 3))
    if IDS_COR is None:
        ordem = textura_c.argsort()
        IDS_COR = [int(ordem[int(q * (len(ordem) - 1))]) for q in (0.1, 0.5, 0.9)]
    ROTULOS_COR = ['plana', 'média', 'texturizada'] if len(IDS_COR) == 3 else [f'teste {i}' for i in IDS_COR]
    xc = todas_c[IDS_COR].to(DEV)
    NC = xc[0].numel()
    print(f'DIV2K 7b: {len(ds_c)} recortes de teste ({P_COR["canais"]} canais, {P_COR["tamanho"]}²) | escolhidos:',
          IDS_COR, '| textura:', [round(float(textura_c[i]), 2) for i in IDS_COR])
"""

COR_MAPAS = r"""
if FAZER_COR:
    with torch.no_grad():
        gc = f30.carregar_gerador(CKPT_HIB_COR, DEV)
        with f30.p_hill_em(torch.float64):
            rho_c = f30.custo(f30.mapa_p(gc, xc.float()))
        rho_c = torch.where((xc <= 0) | (xc >= 255), torch.full_like(rho_c, f30.CUSTO_MOLHADO), rho_c)
        rHc, rBc = f30.custo_hill(xc), (rho_c, rho_c)
        pHc = sum(f30.achar_lambda(*rHc, BPP * NC))
        pBc = sum(f30.achar_lambda(*rBc, BPP * NC))
        dHc = f30.simular_embutimento(xc, *rHc, BPP * NC, torch.Generator().manual_seed(SEMENTE))
        dBc = f30.simular_embutimento(xc, *rBc, BPP * NC, torch.Generator().manual_seed(SEMENTE))
    lisoc = rHc[0] >= rHc[0].flatten(1).quantile(0.75, dim=1).view(-1, 1, 1, 1)
    for i, r in enumerate(ROTULOS_COR):
        linha = [f'{r:12s}']
        for nome, d in (('HILL', dHc), ('híbrido', dBc)):
            m = d[i] != 0
            por_canal = m.flatten(1).sum(1).double() / m.sum().clamp_min(1)
            multi = (m.sum(0) >= 2).sum() / m.any(0).sum().clamp_min(1)
            linha.append(f'{nome}: taxa {m.double().mean():.2%}, R/G/B ' + '/'.join(f'{v:.0%}' for v in por_canal)
                         + f', {(m & lisoc[i]).sum() / m.sum().clamp_min(1):.1%} no quartil liso, '
                         f'{multi:.1%} dos pixels alterados em 2+ canais')
        print(' | '.join(linha))
"""

COR_FIGURA = r"""
if FAZER_COR:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    cpu3 = lambda t: t.detach().double().cpu().numpy()
    XC, PHC, PBC, DHC, DBC = map(cpu3, (xc, pHc, pBc, dHc, dBc))
    PHm, PBm = PHC.mean(1), PBC.mean(1)
    RAZ_C = np.log10(np.clip(PBm, 1e-6, None) / np.clip(PHm, 1e-6, None))
    col_c = ['capa', 'p HILL (média RGB)', 'p híbrido (média RGB)', 'log$_{10}$(p híbrido / p HILL)',
             'alterações HILL', 'alterações híbrido']
    fig, eixos = plt.subplots(len(IDS_COR), len(col_c), figsize=(2.0 * len(col_c), 2.15 * len(IDS_COR)),
                              squeeze=False)
    for i in range(len(IDS_COR)):
        vmax = np.percentile(np.stack([PHm[i], PBm[i]]), 99.5)
        paineis = [(XC[i].transpose(1, 2, 0) / 255.0, {}),
                   (PHm[i], dict(cmap='magma', vmin=0, vmax=vmax)),
                   (PBm[i], dict(cmap='magma', vmin=0, vmax=vmax)),
                   (np.clip(RAZ_C[i], -2, 2), dict(cmap='RdBu_r', norm=TwoSlopeNorm(0, -2, 2))),
                   (np.abs(DHC[i]).transpose(1, 2, 0), {}),
                   (np.abs(DBC[i]).transpose(1, 2, 0), {})]
        for j, (img, kw) in enumerate(paineis):
            ax = eixos[i, j]
            im = ax.imshow(img, interpolation='nearest', **kw)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(col_c[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(ROTULOS_COR[i], fontsize=9)
            if j == 3 and i == len(IDS_COR) - 1:
                fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.04, ticks=[-2, 0, 2])
    plt.tight_layout()
    DESTINO = os.path.join(BASE, 'figuras')
    os.makedirs(DESTINO, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(DESTINO, f'mapas_custo_rgb.{ext}'), dpi=300, bbox_inches='tight')
    np.savez_compressed(os.path.join(DESTINO, 'mapas_custo_rgb.npz'), ids=np.array(IDS_COR), capa=XC, p_hill=PHC,
                        p_hibrido=PBC, alt_hill=DHC, alt_hibrido=DBC, bpp=BPP)
    print('gravado em', DESTINO)
    plt.show()
"""


def CELULAS_COR(envolver=lambda t: t):
    return [md("## Colorido (DIV2K 7b, RGB)\nMesma figura com o `hibrido` treinado no DIV2K 7b (128², 3 canais). "
               "Os mapas de p são a média dos 3 canais; nas alterações, cada cor acesa é o canal alterado "
               "(branco = os 3). Imprime a divisão das alterações por canal e quantos pixels mudam em 2+ canais. "
               "Desligue com `FAZER_COR = False`."),
            code(envolver(COR_DADOS)), code(envolver(COR_MAPAS)), code(envolver(COR_FIGURA))]


def main():
    cells = [md(INTRO), md("## 0. Configuração\n`IDS = None` escolhe as 3 imagens pela textura; para fixar, "
                           "passe uma lista de índices do teste (0 a 499)."), code(CONFIG),
             md("## 1. Dispositivo"), code(PIP),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código")]
    for m in MODULOS + ["fase46_baselines.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Imagens de teste"), code(DADOS),
              md("## 5. Mapas\nTambém imprime, por imagem, quanto das alterações cai no quartil mais liso "
                 "(maior custo HILL): número para o texto da figura."), code(MAPAS),
              md("## 6. Figura"), code(FIGURA)] + CELULAS_COR()
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "mapas_custo_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
