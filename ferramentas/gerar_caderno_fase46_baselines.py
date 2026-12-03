import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import GPU, MODULOS, RAIZ, code, md

INTRO = r"""
# Fase 4.6 - Baselines externos, em um único caderno (BOSS)
Mesma régua da Fase 4.0 (`srnet_cur` fresca, 60 épocas, P_E e ΔP_E vs HILL com IC 95%), nas mesmas pastas do Drive:
HILL e `hibrido` que já estão nas tabelas são reaproveitados, só o que falta é treinado. Quatro partes, em sequência:

1. **Clássicos** (BOSS 128, 0,4 e 0,2): S-UNIWARD, LSB por substituição e ±1 uniforme.
2. **Ocultação profunda a 0,0625** (BOSS 128): adaptação do STEGS2GAN (gerador residual da Fase 2.5) e o denso da
   Fase 2, contra HILL, `hibrido`, ±1 e LSB na mesma carga. O log mostra a acurácia de bits após arredondar.
3. **0,0625 no BOSS 256**: HILL, `hibrido` e ±1 (controle positivo). Se o ±1 também ficar em P_E ~0,5, a régua
   não tem poder nessa carga e a célula é inválida.
4. **Ablação estilo UT-GAN**: o mesmo gerador e o mesmo laço, mas custo aprendido **do zero** (p inicial uniforme,
   sem HILL), só BCE (sem WGAN), sem regularização em z. Treina o gerador (30 épocas) e mede a 0,4 e 0,2.

Executar tudo e deixar. Retomável: se a sessão cair, rode tudo de novo; o que já está nas tabelas é pulado.
Para cortar tempo, tire partes de `PARTES` ou sementes de `SEMENTES`.
"""

CONFIG = r"""
PARTES = ['classicos', 'profundo', 'boss256', 'utgan']
SEMENTES = [1234, 1235]
SEMENTES_256 = [1234]
CARGAS = [0.4, 0.2]
CARGA_BAIXA = 0.0625
DETECTORES = ['srnet_cur']
EPOCAS = 60
EPOCAS_UTGAN = 30
PARES_POR_LOTE = 32
LIMITE_HORAS = None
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
SAIDA = {128: os.path.join(PASTA_SAIDA_BASE, 'phase40', 'boss_longo60'),
         256: os.path.join(PASTA_SAIDA_BASE, 'phase40', 'boss_t256_longo60')}
for t, p in SAIDA.items():
    os.makedirs(p, exist_ok=True)
    tem = os.path.exists(os.path.join(p, 'resultados_fase40.csv'))
    print(f'{t}²: {p}', '(tabela OK)' if tem else '(SEM tabela: tudo será treinado)')
ESPELHO_30 = os.path.join(PASTA_SAIDA_BASE, 'phase30', 'boss', 'hibrido')
CKPT_HIB = os.path.join(ESPELHO_30, 'hibrido', 'ckpt_last.pt')
assert os.path.exists(CKPT_HIB), f'ckpt do hibrido não encontrado em {CKPT_HIB}: PARE'
PROFUNDOS = []
for nome, pasta, arq in (('stegs2gan', 'phase2_residual', 'residual'), ('denso', 'phase2_bossbase', 'denso')):
    ck = os.path.join(PASTA_SAIDA_BASE, pasta, 'ckpt_best.pt')
    if os.path.exists(ck):
        PROFUNDOS.append({'nome': nome, 'tipo': 'profundo', 'ckpt': ck, 'arquitetura': arq})
    print(f'ocultação profunda {nome}:', ck if os.path.exists(ck) else 'SEM ckpt (pulado)')
"""

PIP = r"""
!pip -q install timm
import timm; print('timm', timm.__version__)
"""

DADOS = r"""
import glob, shutil, importlib, json, csv
import torch
import fase30_custo_wgan as f30
import fase40_pe as f40
import fase46_baselines as f46
importlib.reload(f30); importlib.reload(f40); importlib.reload(f46)
origem = os.path.join(PASTA_DADOS_BASE, 'BOSSbase_1.01')
PASTA = '/content/datasets/BOSSbase_1.01'
n = len(glob.glob(os.path.join(origem, '*.pgm')))
assert n > 0, f'BOSSBase não encontrado em {origem}'
if len(glob.glob(PASTA + '/*.pgm')) < n:
    shutil.copytree(origem, PASTA, dirs_exist_ok=True)

def cfg_de(tam):
    sub = 'boss_longo60' if tam == 128 else 'boss_t256_longo60'
    return dict(pasta_dados=PASTA, conjunto='boss', canais=1, tamanho_img=tam, epocas=EPOCAS,
                pares_por_lote=PARES_POR_LOTE, limite_horas=LIMITE_HORAS,
                pasta_saida=f'/content/runs/phase40/{sub}', espelho=SAIDA[tam])

HILL = {'nome': 'HILL', 'tipo': 'hill'}
HIB = {'nome': 'hibrido', 'tipo': 'custo', 'ckpt': CKPT_HIB}
UNIF = {'nome': 'unif', 'tipo': 'unif'}
SUNI = {'nome': 'suniward', 'tipo': 'suniward'}
LSBR = {'nome': 'lsb_subst', 'tipo': 'lsbr'}

cam, _, _, idx_te = f40.dividir(dict(f40.CONFIG, **cfg_de(128)))
from fase0_codificador_decodificador import DatasetImagens
ds = DatasetImagens([cam[i] for i in idx_te[:8]], 1, 128, treino=False)
x255 = torch.stack([torch.round(ds[i] * 255.0) for i in range(len(ds))]).cuda().double()
rng = torch.Generator().manual_seed(0)
rp, rm = f46.custo_suniward(x255)
y = f46.estego_suniward(x255, 0.4, rng)
taxa_s = (y != x255).double().mean().item()
taxa_h = (f30.estego_hill(x255, 0.4, rng) != x255).double().mean().item()
taxa_l = (f46.estego_lsbr(x255, 0.4, rng) != x255).double().mean().item()
finito = rp[rp < f30.CUSTO_MOLHADO]
assert torch.isfinite(rp).all() and finito.min() > 0, 'custo do S-UNIWARD inválido: PARE'
assert 0.5 < taxa_s / taxa_h < 2.0, f'S-UNIWARD altera {taxa_s:.2%} contra {taxa_h:.2%} do HILL: PARE'
assert abs(taxa_l - 0.2) < 0.01, f'LSB por substituição a 0,4 deveria alterar ~20%, alterou {taxa_l:.2%}: PARE'
print(f'sanidade a 0,4 bpp: S-UNIWARD altera {taxa_s:.2%} (HILL {taxa_h:.2%}), custo mediano {finito.median():.2f} | '
      f'LSB por substituição altera {taxa_l:.2%}')
"""

PARTE1 = r"""
if 'classicos' in PARTES:
    f40.rodar([HILL, HIB, SUNI, LSBR, UNIF], cargas=CARGAS, detectores=DETECTORES, sementes=SEMENTES, cfg=cfg_de(128))
"""

PARTE2 = r"""
if 'profundo' in PARTES:
    f40.rodar([HILL, HIB, UNIF, LSBR] + PROFUNDOS, cargas=[CARGA_BAIXA], detectores=DETECTORES, sementes=SEMENTES,
              cfg=cfg_de(128))
"""

PARTE3 = r"""
if 'boss256' in PARTES:
    f40.rodar([HILL, HIB, UNIF], cargas=[CARGA_BAIXA], detectores=DETECTORES, sementes=SEMENTES_256, cfg=cfg_de(256))
"""

PARTE4 = r"""
UTGAN_DIR = os.path.join(ESPELHO_30, 'utgan')
CKPT_UT = os.path.join(UTGAN_DIR, 'ckpt_last.pt')

def epocas_ut():
    if not os.path.exists(CKPT_UT):
        return 0
    return torch.load(CKPT_UT, map_location='cpu', weights_only=False)['epoca']

if 'utgan' in PARTES:
    est = json.load(open(os.path.join(ESPELHO_30, 'esteganalisador.json')))
    if epocas_ut() < EPOCAS_UTGAN:
        f30.treinar(dict(pasta_dados=PASTA, canais=1, tamanho_img=128, bpp=0.4, epocas=EPOCAS_UTGAN,
                         base='uniforme', adversario='bce', norma_critico='batch',
                         critico_inicial=est['arquivo_bn'], critico_wgan_inicial=est['arquivo'],
                         lambda_wgan=0.0, lambda_adv=1.0, lambda_z=0.0, lambda_drift=1e-3,
                         pasta_saida='/content/runs/phase30/boss/hibrido/utgan', espelho=UTGAN_DIR))
    assert epocas_ut() >= EPOCAS_UTGAN, f'gerador UT-GAN parou na época {epocas_ut()}: rode de novo para continuar'
    c = os.path.join(UTGAN_DIR, 'metricas.csv')
    if os.path.exists(c):
        ls = list(csv.DictReader(open(c, encoding='utf-8')))[-5:]
        m = lambda k: sum(float(l[k]) for l in ls) / len(ls)
        print(f"UT-GAN (5 últimas épocas): AUC do laço {m('auc_laco'):.3f} × HILL {m('auc_laco_hill'):.3f} | "
              f"taxa {m('taxa'):.2%} × HILL {m('taxa_hill'):.2%}")
    UT = {'nome': 'utgan', 'tipo': 'custo', 'ckpt': CKPT_UT}
    f40.rodar([HILL, HIB, UT], cargas=CARGAS, detectores=DETECTORES, sementes=SEMENTES, cfg=cfg_de(128))
"""

RESUMO = r"""
importlib.reload(f40)
for tam in (128, 256):
    print(f'\n#################### BOSS {tam}² ####################')
    r = f40.resumo(SAIDA[tam], comparar=(('hibrido', 'suniward'), ('hibrido', 'utgan'), ('suniward', 'HILL'),
                                         ('hibrido', 'stegs2gan'), ('stegs2gan', 'unif'), ('hibrido', 'unif')))
    if r:
        with open(os.path.join(SAIDA[tam], 'resumo_fase46.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
    linhas = f40._ler_tabela(os.path.join(SAIDA[tam], 'resultados_fase40.csv'))
    pe = lambda met: [float(l['pe']) for l in linhas if l['metodo'] == met and float(l['bpp']) == CARGA_BAIXA]
    if pe('unif'):
        u = sum(pe('unif')) / len(pe('unif'))
        print(f"\ncontrole a {CARGA_BAIXA:g} em {tam}²: ±1 com P_E {u:.3f} -> "
              + ('régua TEM poder nessa carga: P_E ~0,5 de HILL/hibrido é resultado real' if u < 0.45 else
                 'régua SEM poder nessa carga (±1 também passa): célula inválida, comparar métodos a 0,2'))
for nome in [p['nome'] for p in PROFUNDOS] + ['lsb_subst']:
    for tam in (128,):
        for l in f40._ler_tabela(os.path.join(SAIDA[tam], 'resultados_fase40.csv')):
            if l['metodo'] == nome and l['semente'] == str(SEMENTES[0]):
                print(f"{nome} @ {l['bpp']}: PSNR {float(l['psnr']):.2f}  taxa {float(l['taxa']):.2%}  P_E {float(l['pe']):.4f}")
"""


def main():
    cells = [md(INTRO), md("## 0. Configuração"), code(CONFIG),
             md("## 1. GPU"), code(GPU),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala o `timm` e grava os módulos de `modelo/`."), code(PIP)]
    for m in MODULOS + ["fase46_baselines.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados e sanidade\nBOSS; confere em 8 imagens que o S-UNIWARD altera na ordem do HILL e "
                 "que o LSB por substituição altera ~metade dos pixels usados."), code(DADOS),
              md("## 5. Parte 1 - clássicos (0,4 e 0,2)\nS-UNIWARD, LSB por substituição e ±1. O `[ALERTA] ... "
                 "altera N× o HILL` do LSB é esperado: ele muda bem mais pixels na mesma carga."), code(PARTE1),
              md("## 6. Parte 2 - ocultação profunda a 0,0625 (128²)"), code(PARTE2),
              md("## 7. Parte 3 - 0,0625 no BOSS 256 (±1 como controle)"), code(PARTE3),
              md("## 8. Parte 4 - ablação estilo UT-GAN\nTreina o gerador do zero (~2-3 h na A100) e mede."),
              code(PARTE4),
              md("## 9. Resumo\nΔP_E vs HILL de todos os métodos, comparações diretas e leitura do controle a "
                 "0,0625. Se a sessão caiu: rode 0-4 e esta."), code(RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "fase46_baselines_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
