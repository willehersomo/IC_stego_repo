import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import GPU, MODULOS, PIP, RAIZ, code, md

INTRO = r"""
# Fase 3.1 - P_E por tamanho (128 × 256)
Os ckpts da Fase 3.0 (treinados em 128²) **sem retreino**, medidos com a régua da Fase 4.0 em 128² e 256².

- **BOSS** (`CONJUNTO = 'boss'`): a mesma imagem redimensionada de 512 para 128 e 256. Comparação limpa de tamanho.
- **DIV2K RGB** (`CONJUNTO = '7b'`): recortes de 128 (7b) e de 256 (7c) das mesmas fotos, split por cena (as 40 cenas
  de teste são as mesmas nos dois tamanhos). Tamanho e conteúdo variam juntos: o recorte de 256 vê mais da cena.

- **bpp fixo:** 0,4 e 0,2 nos dois tamanhos (lei da raiz quadrada: em 256 deve ficar mais detectável).
- **root rate (∝ √N):** 0,4 em 128² ↔ 0,2 em 256² (mesma carga por √pixel; deve ficar ≈ igual).

Pergunta: a vantagem do `hibrido` sobre o HILL se mantém, cresce ou some em 256²?
"""

CONFIG = r"""
CONJUNTO = 'boss'
TAMANHOS = [128, 256]
PASTAS = {'boss': {128: 'boss_longo60', 256: 'boss_t256_longo60'},
          '7b': {128: '7b_longo60', 256: '7c_longo60'}}[CONJUNTO]
CARGAS = [0.4, 0.2]
DETECTORES = {128: ['srnet_cur'], 256: ['srnet_cur']}
SEMENTES = [1234, 1235]
BRACOS = ['hibrido']
EPOCAS = 60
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
ESPELHO_30 = os.path.join(PASTA_SAIDA_BASE, 'phase30', CONJUNTO, 'hibrido')
SAIDAS = {t: os.path.join(PASTA_SAIDA_BASE, 'phase40', PASTAS[t]) for t in TAMANHOS}
for s in SAIDAS.values():
    os.makedirs(s, exist_ok=True)
CKPT = {}
for nome in BRACOS:
    ck = os.path.join(ESPELHO_30, nome, 'ckpt_last.pt')
    if os.path.exists(ck):
        CKPT[nome] = ck
    print(f'{CONJUNTO}/{nome}:', 'ckpt OK' if os.path.exists(ck) else 'SEM ckpt (será pulado)')
assert CKPT, 'nenhum ckpt da Fase 3.0 encontrado: PARE e confira ESPELHO_30'
for t, s in SAIDAS.items():
    print(f'Drive OK -> {t}² em', s)
"""

DADOS = r"""
import glob, os, shutil, subprocess, importlib
import fase30_custo_wgan as f30
import fase40_pe as f40
importlib.reload(f30); importlib.reload(f40)
PASTA = {}
if CONJUNTO == 'boss':
    origem = os.path.join(PASTA_DADOS_BASE, 'BOSSbase_1.01')
    local = '/content/datasets/BOSSbase_1.01'
    n = len(glob.glob(os.path.join(origem, '*.pgm')))
    assert n > 0, f'BOSSBase não encontrado em {origem}'
    if len(glob.glob(local + '/*.pgm')) < n:
        shutil.copytree(origem, local, dirs_exist_ok=True)
    PASTA = {t: local for t in TAMANHOS}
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
    for t, passo in ((128, '7b'), (256, '7c')):
        if t in TAMANHOS:
            PASTA[t], P = f30.preparar(passo, PASTA_FONTES, '/content/datasets')
            assert P['tamanho'] == t
    CANAIS = 3
else:
    raise ValueError(CONJUNTO)
print(CONJUNTO, PASTA, 'canais', CANAIS)
"""

RODAR = r"""
import time
METODOS = [{'nome': 'HILL', 'tipo': 'hill'}]
METODOS += [{'nome': n, 'tipo': 'custo', 'ckpt': c} for n, c in CKPT.items()]

def cfg_de(tam, **extra):
    return dict(pasta_dados=PASTA[tam], conjunto=CONJUNTO, canais=CANAIS, tamanho_img=tam, epocas=EPOCAS,
                pares_por_lote=PARES_POR_LOTE, pasta_saida=f'/content/runs/phase40/{PASTAS[tam]}',
                espelho=SAIDAS[tam], **extra)

t0 = time.time()
for semente in SEMENTES:
    for tam in TAMANHOS:
        resta = None
        if LIMITE_HORAS:
            resta = LIMITE_HORAS - (time.time() - t0) / 3600
            if resta <= 0:
                print('[parada] limite de horas: rode de novo para continuar'); break
        print(f'\n########## semente {semente} · {tam}² ##########')
        f40.rodar(METODOS, cargas=CARGAS, detectores=DETECTORES[tam], sementes=[semente],
                  cfg=cfg_de(tam, limite_horas=resta))
"""

CORRIGIR = r"""
import csv, glob, os, time, importlib
importlib.reload(f40)
TAM = 128
REFAZER = [('srnet_cur', 1235)]
METODOS = [{'nome': 'HILL', 'tipo': 'hill'}]
METODOS += [{'nome': n, 'tipo': 'custo', 'ckpt': c} for n, c in CKPT.items()]

def invalido(l):
    return float(l['pe_val']) > 0.45 or int(float(l['epoca_escolhida'])) <= 2

def limpar(pasta):
    tab = os.path.join(pasta, 'resultados_fase40.csv')
    if not os.path.exists(tab):
        return []
    with open(tab, encoding='utf-8') as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        return []
    ruins = [l for l in linhas if invalido(l)]
    if not ruins:
        return []
    campos = list(linhas[0])
    marca = time.strftime('%Y%m%d_%H%M%S')
    os.rename(tab, tab + '.bak_' + marca)
    with open(tab, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos); w.writeheader(); w.writerows([l for l in linhas if not invalido(l)])
    inv = os.path.join(pasta, 'invalidos_fase40.csv')
    novo = not os.path.exists(inv)
    with open(inv, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos + ['retirado_em'])
        if novo:
            w.writeheader()
        for l in ruins:
            w.writerow({**l, 'retirado_em': marca})
    return ruins

def cfg_de(tam, **extra):
    return dict(pasta_dados=PASTA[tam], conjunto=CONJUNTO, canais=CANAIS, tamanho_img=tam, epocas=EPOCAS,
                pares_por_lote=PARES_POR_LOTE, pasta_saida=f'/content/runs/phase40/{PASTAS[tam]}',
                espelho=SAIDAS[tam], **extra)

PASTAS_128 = [SAIDAS[TAM], f'/content/runs/phase40/{PASTAS[TAM]}']
retirados = []
for pasta in PASTAS_128:
    ruins = limpar(pasta)
    if pasta == SAIDAS[TAM]:
        retirados = ruins
print(f'[limpa ] {len(retirados)} linhas inválidas retiradas da tabela do Drive (cópia em invalidos_fase40.csv):')
for l in retirados:
    print(f"   {l['metodo']:>8} @ {l['bpp']} {l['detector']:>10} s{l['semente']}: P_E {float(l['pe']):.4f}  "
          f"P_E val {float(l['pe_val']):.4f}  época {l['epoca_escolhida']}")

mortos = {(l['detector'], int(l['semente'])) for l in retirados} & set(REFAZER)
for det, sem in mortos:
    for pasta in PASTAS_128:
        for cur in glob.glob(os.path.join(pasta, 'curriculo', f'{det}_*_s{sem}_*.pt')):
            os.rename(cur, cur + '.morto')
            print('[curric] retirado:', cur)

for det, sem in REFAZER:
    f40.rodar(METODOS, cargas=CARGAS, detectores=[det], sementes=[sem], cfg=cfg_de(TAM))

with open(os.path.join(SAIDAS[TAM], 'resultados_fase40.csv'), encoding='utf-8') as f:
    novas = [l for l in csv.DictReader(f) if (l['detector'], int(l['semente'])) in set(REFAZER)]
print('\n[confere] treinos refeitos:')
for l in novas:
    ok = 'INVÁLIDO de novo' if invalido(l) else 'ok'
    print(f"   {l['metodo']:>8} @ {l['bpp']} {l['detector']:>10} s{l['semente']}: P_E {float(l['pe']):.4f}  "
          f"AUC {float(l['auc']):.4f}  época {l['epoca_escolhida']}  -> {ok}")
"""

NOVA_SEMENTE = r"""
import csv, importlib
importlib.reload(f40)
SEMENTE_NOVA = 1236
TAMANHOS_NOVA = [128]
DETECTORES_NOVA = ['srnet_cur']
METODOS = [{'nome': 'HILL', 'tipo': 'hill'}]
METODOS += [{'nome': n, 'tipo': 'custo', 'ckpt': c} for n, c in CKPT.items()]

def cfg_de(tam, **extra):
    return dict(pasta_dados=PASTA[tam], conjunto=CONJUNTO, canais=CANAIS, tamanho_img=tam, epocas=EPOCAS,
                pares_por_lote=PARES_POR_LOTE, pasta_saida=f'/content/runs/phase40/{PASTAS[tam]}',
                espelho=SAIDAS[tam], **extra)

for tam in TAMANHOS_NOVA:
    print(f'\n########## semente {SEMENTE_NOVA} · {tam}² ##########')
    f40.rodar(METODOS, cargas=CARGAS, detectores=DETECTORES_NOVA, sementes=[SEMENTE_NOVA], cfg=cfg_de(tam))
    with open(os.path.join(SAIDAS[tam], 'resultados_fase40.csv'), encoding='utf-8') as f:
        novas = [l for l in csv.DictReader(f) if int(l['semente']) == SEMENTE_NOVA and l['detector'] in DETECTORES_NOVA]
    print(f'\n[confere] semente {SEMENTE_NOVA} · {tam}²:')
    for l in novas:
        ruim = float(l['pe_val']) > 0.45 or int(float(l['epoca_escolhida'])) <= 2
        print(f"   {l['metodo']:>8} @ {l['bpp']} {l['detector']:>10}: P_E {float(l['pe']):.4f}  "
              f"AUC {float(l['auc']):.4f}  época {l['epoca_escolhida']}  -> {'INVÁLIDO' if ruim else 'ok'}")
"""

RESUMO = r"""
import csv, importlib
importlib.reload(f40)
RES = {}
for tam in TAMANHOS:
    print(f'\n########## {tam}² ##########')
    cenas = f40.grupos_por_cena(dict(pasta_dados=PASTA[tam], conjunto=CONJUNTO, canais=CANAIS, tamanho_img=tam))
    print('bootstrap por', 'cena (%d cenas)' % len(set(cenas)) if cenas is not None else 'imagem')
    r = f40.resumo(SAIDAS[tam], cenas=cenas, comparar=())
    RES[tam] = r
    if r:
        with open(os.path.join(SAIDAS[tam], 'resumo_fase40.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
"""

COMPARA = r"""
def linha(tam, bpp, met, det='srnet_cur'):
    for r in RES.get(tam) or []:
        if r['detector'] == det and r['metodo'] == met and abs(float(r['bpp']) - bpp) < 1e-9:
            return r
    return None

def fmt(r, delta=True):
    if r is None:
        return f"{'-':>34}"
    if not delta:
        return f"{r['pe_media']:.4f} (n={r['n_sementes']})".rjust(34)
    return f"{r['pe_media']:.4f} {r['delta_pe']:+.4f} [{r['ic_baixo']:+.3f}, {r['ic_alto']:+.3f}]".rjust(34)

for det in sorted({d for ds in DETECTORES.values() for d in ds}):
    print('=' * 100)
    print(f'Fase 3.1 - {CONJUNTO}, {det}, P_E e ΔP_E do hibrido vs HILL (IC 95%)')
    print('=' * 100)
    print(f"{'regime':<26}{'HILL':>34}{'hibrido: P_E  ΔP_E  [IC]':>40}")
    for nome, (tam, bpp) in [('bpp fixo 0,4 · 128²', (128, 0.4)), ('bpp fixo 0,4 · 256²', (256, 0.4)),
                             ('bpp fixo 0,2 · 128²', (128, 0.2)), ('bpp fixo 0,2 · 256²', (256, 0.2)),
                             ('root rate: 0,4 · 128²', (128, 0.4)), ('root rate: 0,2 · 256²', (256, 0.2))]:
        print(f"{nome:<26}{fmt(linha(tam, bpp, 'HILL', det), delta=False)}{fmt(linha(tam, bpp, 'hibrido', det)):>40}")
print('=' * 100)
print('Esperado pela lei da raiz quadrada: no bpp fixo o P_E do HILL CAI de 128 para 256;')
print('no root rate fica ≈ igual. A pergunta é o ΔP_E: se ele se mantém, o custo aprendido generaliza de tamanho.')
"""


INTRO_DIV2K = r"""
# Fase 3.1 + 4.0 no DIV2K RGB (para deixar rodando)
Executar tudo e deixar. Mede, com 60 épocas e os ckpts da Fase 3.0 sem retreino:

- **Fase 4.0, treino longo do 7b (128²):** HILL × `hibrido`, 0,4 e 0,2 bpp, `srnet_cur` e `effnet_cur`.
- **Fase 3.1, 7c (256²):** HILL × `hibrido`, 0,4 e 0,2 bpp, `srnet_cur`.

Recortes de 128 (7b) e 256 (7c) das mesmas fotos, split por cena: as 40 cenas de teste são as mesmas nos dois
tamanhos. Tamanho e conteúdo variam juntos (o recorte de 256 vê mais da cena). Ordem: semente > tamanho > carga >
detector > método; cada semente terminada já dá a tabela inteira. Retomável: se a sessão cair, rode tudo de novo e
o que já está na tabela do Drive é pulado (o treino que estava no meio recomeça). No fim, o resumo sai sozinho.
"""

CONFIG_DIV2K = CONFIG.replace("CONJUNTO = 'boss'", "CONJUNTO = '7b'").replace(
    "DETECTORES = {128: ['srnet_cur'], 256: ['srnet_cur']}",
    "DETECTORES = {128: ['srnet_cur', 'effnet_cur'], 256: ['srnet_cur']}")


def montar(intro, config, destino, corrigir=None):
    cells = [md(intro), md("## 0. Configuração"), code(config),
             md("## 1. GPU"), code(GPU),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala o `timm` e grava os módulos de `modelo/`."), code(PIP)]
    for m in MODULOS:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados\nBOSS redimensionado de 512 para 128 e 256; DIV2K em recortes de 128 (7b) e 256 (7c)."), code(DADOS),
              md("## 5. Medida\nSemente > tamanho > carga > método. Retomável: o que já está na tabela de "
                 "cada pasta é pulado."), code(RODAR),
              ]
    if corrigir:
        cells += [md("## 5b. Refazer os treinos inválidos (20/11)\nNão rode a célula 5. Rode 0-4, esta, e depois 6-7. "
                     "Tira da tabela os treinos em que o detector não aprendeu (P_E val > 0,45 ou melhor época ≤ 2), "
                     "guarda-os em `invalidos_fase40.csv`, aposenta o currículo morto do `srnet_cur` s1235 e refaz "
                     "só esses treinos (~1h20 na A100). O `effnet_cur` a 0,2 sai da tabela e não é refeito."),
                  code(corrigir),
                  md("## 5c. Terceira semente (1236), 7b 128², `srnet_cur`\nNão rode a célula 5. Rode 0-4, esta, e "
                     "depois 6-7. O currículo da semente nova é treinado do zero (~5 min) e os 4 treinos levam ~17 min "
                     "cada na A100. No fim, confere se o detector aprendeu."),
                  code(NOVA_SEMENTE)]
    cells += [md("## 6. Resumo por tamanho\nP_E por semente, ΔP_E vs HILL e IC 95% por bootstrap pareado. "
                 "Se o ambiente reiniciou, rode antes as células 0-4 (pulando a 5)."), code(RESUMO),
              md("## 7. Comparação entre tamanhos\nbpp fixo × root rate."), code(COMPARA)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


def main():
    montar(INTRO, CONFIG, os.path.join(RAIZ, "notebooks", "fase31_pe_colab.ipynb"))
    montar(INTRO_DIV2K, CONFIG_DIV2K, os.path.join(RAIZ, "notebooks", "fase31_40_div2k_colab.ipynb"),
          corrigir=CORRIGIR)


if __name__ == "__main__":
    main()
