import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import GPU, MODULOS, RAIZ, code, md
from gerar_caderno_fase46_baselines import DADOS, DRIVE, PIP
import gerar_caderno_mapas_custo as mc

INTRO = r"""
# Fase 4.6c - 2ª semente do 0,0625 no BOSS 256 + figura de mapas de custo
Duas partes independentes, na ordem:

1. **Figura de mapas de custo** (~1-2 min, sem treino, mais alguns minutos para recortar o DIV2K da versão colorida): a mesma
   do `mapas_custo_colab.ipynb`, em cinza (BOSS) e em cor (DIV2K 7b). Vem primeiro para
   ficar pronta mesmo se a sessão cair no treino. Saída em `IC_stego/figuras/` (`mapas_custo.pdf`, `.png`, `.npz`).
2. **0,0625 no BOSS 256, semente 1235**: HILL e `hibrido` (`srnet_cur`, 60 épocas), na pasta
   `phase40/boss_t256_longo60`. O ±1 não é retreinado: o controle da s1234 já mostrou que a régua tem
   poder nessa carga.

Estimativa: ~2,2 h na A100 (~26 unidades). Retomável: o que já está na tabela é pulado.
"""

CONFIG = r"""
SEMENTES_256 = [1234, 1235]
CARGA_BAIXA = 0.0625
DETECTORES = ['srnet_cur']
EPOCAS = 60
PARES_POR_LOTE = 32
LIMITE_HORAS = None
BPP = 0.4
BPP_PROFUNDO = 0.0625
IDS = None
SEMENTE = 7
FAZER_FIGURA = True
FAZER_COR = True
IDS_COR = None
FAZER_256 = True
"""

DEV = r"""
DEV = 'cuda'
"""

MEDIR = r"""
if FAZER_256:
    ja = [l for l in f40._ler_tabela(os.path.join(SAIDA[256], 'resultados_fase40.csv'))
          if float(l['bpp']) == CARGA_BAIXA]
    print(f'[tabela 256] linhas a {CARGA_BAIXA:g}:', sorted((l['metodo'], l['semente']) for l in ja))
    f40.rodar([HILL, HIB], cargas=[CARGA_BAIXA], detectores=DETECTORES, sementes=SEMENTES_256, cfg=cfg_de(256))
"""

RESUMO = r"""
importlib.reload(f40)
r = f40.resumo(SAIDA[256], comparar=(('hibrido', 'unif'),))
if r:
    with open(os.path.join(SAIDA[256], 'resumo_fase46c.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
for l in f40._ler_tabela(os.path.join(SAIDA[256], 'resultados_fase40.csv')):
    if float(l['bpp']) == CARGA_BAIXA:
        print(f"{l['metodo']:8s} s{l['semente']}: P_E {float(l['pe']):.4f}")
"""


def figura(trecho):
    return "if FAZER_FIGURA:\n" + "\n".join("    " + l if l.strip() else l for l in trecho.strip("\n").split("\n"))


def main():
    cells = [md(INTRO), md("## 0. Configuração"), code(CONFIG),
             md("## 1. GPU"), code(GPU + DEV),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala o `timm` e grava os módulos de `modelo/`."), code(PIP)]
    for m in MODULOS + ["fase46_baselines.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados"), code(DADOS),
              md("## 5. Figura - imagens de teste\n`IDS = None` escolhe plana, média e texturizada pela textura."),
              code(figura(mc.DADOS)),
              md("## 6. Figura - mapas\nImprime, por imagem, quanto das alterações cai no quartil mais liso: "
                 "mande esta saída e o `mapas_custo.npz`."), code(figura(mc.MAPAS)),
              md("## 7. Figura - desenho"), code(figura(mc.FIGURA))]
    cells += mc.CELULAS_COR(figura)
    cells += [
              md("## 8. 0,0625 no BOSS 256, semente 1235 (HILL e hibrido)"), code(MEDIR),
              md("## 9. Resumo do 256\nSe a sessão caiu: rode 0-4, a 8 (pula o que já está) e esta."), code(RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "fase46_256s2_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
