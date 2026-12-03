import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import GPU, MODULOS, RAIZ, code, md
from gerar_caderno_fase46_baselines import DADOS, DRIVE, PIP

INTRO = r"""
# Fase 4.6b - baselines na EfficientNet (BOSS 128)
Fecha a lacuna da 4.6: S-UNIWARD e `utgan` só tinham sido medidos na `srnet_cur`, da mesma família do laço.
Aqui eles são medidos na `effnet` (EfficientNet-B0 do ImageNet), com a mesma régua da effnet da Fase 4.0:
**20 épocas, pasta `phase40/boss`**, onde HILL e `hibrido` já estão com 3 sementes (são reaproveitados).

- Treina 12 detectores: {S-UNIWARD, utgan} × {0,4; 0,2} × sementes 1234, 1235, 1236.
- Estimativa: ~1 a 1,5 h na A100. O tempo real aparece no `restam ~X min` da 1ª época.
- As sementes rodam em ordem; dá para parar depois da 1235 (8 treinos, ~45 min).
- Retomável: se a sessão cair, rode tudo de novo; o que já está na tabela é pulado.

Pré-requisito: o gerador `utgan` treinado na 4.6 (`phase30/boss/hibrido/utgan/ckpt_last.pt`).
"""

CONFIG = r"""
SEMENTES = [1234, 1235, 1236]
CARGAS = [0.4, 0.2]
DETECTORES = ['effnet']
EPOCAS = 20
PARES_POR_LOTE = 32
LIMITE_HORAS = None
"""

MEDIR = r"""
SAIDA_EFF = os.path.join(PASTA_SAIDA_BASE, 'phase40', 'boss')
assert os.path.exists(os.path.join(SAIDA_EFF, 'resultados_fase40.csv')), f'tabela da 4.0 (20 ép.) não está em {SAIDA_EFF}: PARE'
CKPT_UT = os.path.join(ESPELHO_30, 'utgan', 'ckpt_last.pt')
assert os.path.exists(CKPT_UT), f'gerador UT-GAN não encontrado em {CKPT_UT}: PARE'
UT = {'nome': 'utgan', 'tipo': 'custo', 'ckpt': CKPT_UT}
ja = [l for l in f40._ler_tabela(os.path.join(SAIDA_EFF, 'resultados_fase40.csv'))
      if l['detector'] == 'effnet' and l['metodo'] in ('HILL', 'hibrido') and int(l.get('epocas', 0)) == EPOCAS]
print(f'[tabela] HILL/hibrido na effnet com {EPOCAS} ép.: {len(ja)} linhas (esperado 12; se for 0, eles serão treinados)')

cfg_eff = dict(pasta_dados=PASTA, conjunto='boss', canais=1, tamanho_img=128, epocas=EPOCAS,
               pares_por_lote=PARES_POR_LOTE, limite_horas=LIMITE_HORAS,
               pasta_saida='/content/runs/phase40/boss', espelho=SAIDA_EFF)
f40.rodar([HILL, HIB, SUNI, UT], cargas=CARGAS, detectores=DETECTORES, sementes=SEMENTES, cfg=cfg_eff)
"""

RESUMO = r"""
importlib.reload(f40)
r = f40.resumo(SAIDA_EFF, comparar=(('hibrido', 'suniward'), ('hibrido', 'utgan'),
                                    ('suniward', 'HILL'), ('utgan', 'HILL')))
if r:
    with open(os.path.join(SAIDA_EFF, 'resumo_fase46_effnet.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
"""


def main():
    cells = [md(INTRO), md("## 0. Configuração"), code(CONFIG),
             md("## 1. GPU"), code(GPU),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala o `timm` e grava os módulos de `modelo/`."), code(PIP)]
    for m in MODULOS + ["fase46_baselines.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados e sanidade do S-UNIWARD"), code(DADOS),
              md("## 5. Medida na effnet (20 épocas)"), code(MEDIR),
              md("## 6. Resumo\nΔP_E vs HILL e comparações diretas. Se a sessão caiu: rode 0-4, a 5 (pula o que "
                 "já está na tabela) e esta."), code(RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "fase46_effnet_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
