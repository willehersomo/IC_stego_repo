import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tirar_comentarios import tirar

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULOS = ["fase0_codificador_decodificador.py", "fase2_wgan_gp.py", "fase25_residual.py",
           "fase3_esteganalisador.py", "fase30_custo_wgan.py", "fase40_pe.py"]


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n")}


def code(texto):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": tirar(texto.strip("\n"))}


INTRO = r"""
# Fase 4.0 - P_E com esteganalisadores independentes
Treina detectores do zero sobre HILL, `hibrido`, `so_bce` e ±1 uniforme e mede P_E, ΔP_E vs HILL (IC 95%), PSNR, SSIM e MSE.
"""


CONFIG = r"""
CONJUNTO = 'boss'
SUBPASTA = '_longo60'
CARGAS = [0.4]
DETECTORES = ['srnet_cur']
SEMENTES = [1234]
BRACOS = ['hibrido']
CONTROLE_UNIF = False
EPOCAS = 60
LIMITE_HORAS = None
"""

GPU = r"""
import torch
assert torch.cuda.is_available(), 'SEM GPU: Ambiente de execução → Alterar o tipo de ambiente → GPU'
print('GPU:', torch.cuda.get_device_name(0),
      '| VRAM %.1f GB' % (torch.cuda.get_device_properties(0).total_memory / 1e9))
"""

DRIVE = r"""
import os
from google.colab import drive
drive.mount('/content/drive')
assert os.path.ismount('/content/drive'), 'o Drive NÃO montou: PARE'
BASE = '/content/drive/MyDrive/IC_stego'
assert os.path.isdir(BASE), f'Drive montado, mas {BASE} não existe. PARE e confira o caminho.'
PASTA_DADOS_BASE = os.path.join(BASE, 'datasets')
PASTA_SAIDA_BASE = os.path.join(BASE, 'runs')
ESPELHO_30 = os.path.join(PASTA_SAIDA_BASE, 'phase30', CONJUNTO, 'hibrido')
SAIDA = os.path.join(PASTA_SAIDA_BASE, 'phase40', CONJUNTO + SUBPASTA)
os.makedirs(SAIDA, exist_ok=True)
CKPT = {}
for nome in BRACOS:
    ck = os.path.join(ESPELHO_30, nome, 'ckpt_last.pt')
    if os.path.exists(ck):
        CKPT[nome] = ck
    print(f'{CONJUNTO}/{nome}:', 'ckpt OK' if os.path.exists(ck) else 'SEM ckpt (será pulado)')
assert CKPT, 'nenhum ckpt da Fase 3.0 encontrado: PARE e confira ESPELHO_30'
print('Drive OK -> saída em', SAIDA)
"""

PIP = r"""
!pip -q install timm
import timm; print('timm', timm.__version__)
"""

DADOS = r"""
import glob, os, shutil, subprocess, importlib
import fase30_custo_wgan as f30
import fase40_pe as f40
importlib.reload(f30); importlib.reload(f40)
if CONJUNTO == 'boss':
    origem = os.path.join(PASTA_DADOS_BASE, 'BOSSbase_1.01')
    PASTA = '/content/datasets/BOSSbase_1.01'
    n = len(glob.glob(os.path.join(origem, '*.pgm')))
    assert n > 0, f'BOSSBase não encontrado em {origem}'
    if len(glob.glob(PASTA + '/*.pgm')) < n:
        shutil.copytree(origem, PASTA, dirs_exist_ok=True)
    CANAIS = 1
elif CONJUNTO == '7b':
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
    PASTA, P = f30.preparar('7b', PASTA_FONTES, '/content/datasets')
    CANAIS = P['canais']
else:
    raise ValueError(CONJUNTO)
print(CONJUNTO, PASTA, 'canais', CANAIS)
"""

RODAR = r"""
METODOS = [{'nome': 'HILL', 'tipo': 'hill'}]
METODOS += [{'nome': n, 'tipo': 'custo', 'ckpt': c} for n, c in CKPT.items()]
if CONTROLE_UNIF:
    METODOS.append({'nome': 'unif', 'tipo': 'unif'})

cfg = dict(pasta_dados=PASTA, conjunto=CONJUNTO, canais=CANAIS, tamanho_img=128, epocas=EPOCAS,
           limite_horas=LIMITE_HORAS, pasta_saida=f'/content/runs/phase40/{CONJUNTO}{SUBPASTA}', espelho=SAIDA)
linhas = f40.rodar(METODOS, cargas=CARGAS, detectores=DETECTORES, sementes=SEMENTES, cfg=cfg)
"""

RESUMO = r"""
import csv, importlib
importlib.reload(f40)
cfg = dict(pasta_dados=PASTA, conjunto=CONJUNTO, canais=CANAIS, tamanho_img=128)
CENAS = f40.grupos_por_cena(cfg)
print('bootstrap por', 'cena (%d cenas)' % len(set(CENAS)) if CENAS is not None else 'imagem')
r = f40.resumo(SAIDA, cenas=CENAS)
if r:
    with open(os.path.join(SAIDA, 'resumo_fase40.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
    print('resumo gravado em', os.path.join(SAIDA, 'resumo_fase40.csv'))
"""


def main():
    cells = [md(INTRO), md("## 0. Configuração"), code(CONFIG),
             md("## 1. GPU"), code(GPU),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala o `timm` e grava os módulos de `modelo/`."), code(PIP)]
    for m in MODULOS:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados\nBOSS redimensionado de 512 para 128; DIV2K em recortes de 128."),
              code(DADOS),
              md("## 5. Medida\nTreina os detectores e mede cada método (retomável pelo CSV no Drive)."), code(RODAR),
              md("## 6. Resumo\nP_E por semente, ΔP_E vs HILL e IC 95% por bootstrap pareado."), code(RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "fase40_pe_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
