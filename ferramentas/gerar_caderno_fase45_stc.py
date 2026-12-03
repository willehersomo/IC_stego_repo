import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gerar_caderno_fase40 import GPU, MODULOS, RAIZ, code, md

INTRO = r"""
# Fase 4.5 - STC real (embutir e extrair de verdade), BOSS e DIV2K RGB
Até aqui o P_E foi medido com o **simulador** de embutimento ótimo. Este caderno troca o simulador por
**Syndrome-Trellis Codes** reais (`pystcstego`, MIT, wrapper do código C++ de Binghamton, ±1 ternário) e mostra,
em cada conjunto de `CONJUNTOS` (BOSS 128 cinza e DIV2K 7b, 128 RGB), em sequência:

1. **Recuperação de 100%:** cada imagem leva uma mensagem aleatória própria, extraída e comparada byte a byte.
2. **Perda de codificação:** taxa de alteração e distorção do STC contra o que o simulador prevê na mesma carga.
3. **P_E com STC real ≈ P_E simulado:** `srnet_cur`, 60 épocas, mesma régua da 4.0. HILL e `hibrido` simulados vêm
   das tabelas `boss_longo60` e `7b_longo60` (copiados, sem retreino); só os dois braços com STC são treinados.

No RGB os 3 canais entram num único código (a carga é bpp × 3 × 128², como no simulador).
Leitura esperada: `HILL_stc` um pouco mais detectável que o `HILL` simulado (perda de codificação) e
`hibrido_stc - HILL_stc` ≈ a vantagem simulada.
Executar tudo e deixar: cada conjunto termina inteiro antes do próximo; retomável pelo Drive.
"""

CONFIG = r"""
CONJUNTOS = ['boss', '7b']
TAMANHO = 128
CARGAS = [0.4]
DETECTORES = ['srnet_cur']
SEMENTES = [1234]
EPOCAS = 60
PARES_POR_LOTE = 32
SEMENTE_STC = 2026
PASTA_ORIGEM = {'boss': 'boss_longo60', '7b': '7b_longo60'}
PASTA_STC = {'boss': 'boss_stc', '7b': '7b_stc'}
PROCESSOS = None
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
CKPT, ORIGEM, SAIDA = {}, {}, {}
for conj in CONJUNTOS:
    CKPT[conj] = os.path.join(PASTA_SAIDA_BASE, 'phase30', conj, 'hibrido', 'hibrido', 'ckpt_last.pt')
    assert os.path.exists(CKPT[conj]), f'ckpt do hibrido ({conj}) não encontrado em {CKPT[conj]}: PARE'
    ORIGEM[conj] = os.path.join(PASTA_SAIDA_BASE, 'phase40', PASTA_ORIGEM[conj])
    assert os.path.exists(os.path.join(ORIGEM[conj], 'resultados_fase40.csv')), f'sem tabela em {ORIGEM[conj]}: PARE'
    SAIDA[conj] = os.path.join(PASTA_SAIDA_BASE, 'phase40', PASTA_STC[conj])
    os.makedirs(SAIDA[conj], exist_ok=True)
    print(f'{conj}: ckpt OK | origem {ORIGEM[conj]} | saída {SAIDA[conj]}')
"""

PIP = r"""!apt-get -qq install -y libboost-dev > /dev/null
!pip -q install timm
import os, sys, glob, subprocess, sysconfig, ctypes
import numpy as np
REPO_STC, COMMIT_STC = '/content/pySTC', '9bad216cd74f08d6b5f2655307abb191613d4bcb'
if not os.path.isdir(REPO_STC):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/daniellerch/pySTC', REPO_STC], check=True)
subprocess.run(['git', '-C', REPO_STC, 'checkout', '-q', '-f', COMMIT_STC], check=True)
d = os.path.join(REPO_STC, 'pystc')
ml = os.path.join(d, 'stc_ml_c.cpp')
cpp = open(ml).read()
xxx = 'num_msg_bits[1] = (uint) (message_length/2 /*+ message_length%2*/ ); // XXX'
assert cpp.count(xxx) == 1, 'pySTC mudou: PARE'
cpp = cpp.replace(xxx, 'num_msg_bits[1] = std::min( m_actual, (uint) floor( binary_entropy_array( cover_length, p20 ) ) );')
open(ml, 'w').write(cpp)
with open(os.path.join(d, 'stc_interface.cpp'), 'a') as f:
    f.write('''
LIBRARY_API int ic_hide(uint n, int* cover, float* costs, uint m, u8* message, int* stego, uint* bits) {
    uint trials = 10;
    uint nb[2] = {0, 0};
    try { stc_pm1_pls_embed(n, cover, costs, m, message, h, 2147483647, stego, nb, trials, 0); }
    catch (...) { return -1; }
    bits[0] = nb[0]; bits[1] = nb[1];
    return 0;
}
LIBRARY_API int ic_unhide(uint n, int* stego, uint n0, uint n1, u8* message) {
    uint nb[2] = {n0, n1};
    try { stc_ml_extract(n, stego, 2, nb, h, message); }
    catch (...) { return -1; }
    return 0;
}
''')
for so in glob.glob(os.path.join(d, 'stc_extension.*.so')):
    os.remove(so)
fontes = ['common.cpp', 'stc_embed_c.cpp', 'stc_extract_c.cpp', 'stc_interface.cpp', 'stc_ml_c.cpp']
subprocess.run(['g++', '-O3', '-shared', '-fPIC', '-std=c++11', '-Wno-narrowing', '-w', '-I' + d,
                '-I' + sysconfig.get_paths()['include']] + [os.path.join(d, f) for f in fontes]
               + ['-o', os.path.join(d, 'stc_extension.ic2.so')], check=True)
for m in [k for k in sys.modules if k == 'pystc' or k.startswith('pystc.')]:
    del sys.modules[m]
if REPO_STC not in sys.path:
    sys.path.insert(0, REPO_STC)
import timm, pystc
lib = pystc.stc
P = ctypes.POINTER
lib.ic_hide.argtypes = [ctypes.c_uint, P(ctypes.c_int), P(ctypes.c_float), ctypes.c_uint, P(ctypes.c_ubyte),
                        P(ctypes.c_int), P(ctypes.c_uint)]
lib.ic_unhide.argtypes = [ctypes.c_uint, P(ctypes.c_int), ctypes.c_uint, ctypes.c_uint, P(ctypes.c_ubyte)]
rng = np.random.default_rng(0)
n = 128 * 128
capa = rng.integers(1, 255, n).astype(np.int32)
custo = np.zeros((n, 3), np.float32)
custo[:, 0] = custo[:, 2] = rng.uniform(0.1, 10, n)
custo[: n // 2, 0] = custo[: n // 2, 2] = 1e7
bits = rng.integers(0, 2, 6552).astype(np.uint8)
st, nb, out = np.zeros(n, np.int32), np.zeros(2, np.uint32), np.zeros(bits.size, np.uint8)
pt = lambda a, t: a.ctypes.data_as(P(t))
assert lib.ic_hide(n, pt(capa, ctypes.c_int), pt(custo, ctypes.c_float), bits.size, pt(bits, ctypes.c_ubyte),
                   pt(st, ctypes.c_int), pt(nb, ctypes.c_uint)) == 0, 'STC falhou ao embutir no autoteste: PARE'
assert int(nb.sum()) == bits.size, f'STC embutiu {int(nb.sum())} de {bits.size} bits: PARE'
assert lib.ic_unhide(n, pt(st, ctypes.c_int), int(nb[0]), int(nb[1]), pt(out, ctypes.c_ubyte)) == 0
assert np.array_equal(out, bits), 'STC não recuperou a mensagem no autoteste: PARE'
assert np.abs(st - capa).max() <= 1, 'STC alterou pixel em mais de 1: PARE'
print('timm', timm.__version__, '| pystc compilado do GitHub', COMMIT_STC[:7], '+ divisão por entropia',
      f'| autoteste ok (camadas {int(nb[1])}+{int(nb[0])} bits, taxa {(st != capa).mean():.2%}, metade molhada)')
"""

DADOS = r"""
import glob, shutil, subprocess, importlib, torch
import fase30_custo_wgan as f30
import fase40_pe as f40
import fase45_stc as f45
importlib.reload(f30); importlib.reload(f40); importlib.reload(f45)

def preparar_dados(conj):
    if conj == 'boss':
        origem = os.path.join(PASTA_DADOS_BASE, 'BOSSbase_1.01')
        local = '/content/datasets/BOSSbase_1.01'
        n = len(glob.glob(os.path.join(origem, '*.pgm')))
        assert n > 0, f'BOSSBase não encontrado em {origem}'
        if len(glob.glob(local + '/*.pgm')) < n:
            shutil.copytree(origem, local, dirs_exist_ok=True)
        return local, 1
    if conj == '7b':
        fontes = '/content/fontes'
        os.makedirs(fontes, exist_ok=True)
        nome_zip, url = 'DIV2K_train_HR.zip', 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip'
        local = os.path.join(fontes, 'DIV2K_train_HR')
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
            subprocess.run(['unzip', '-q', '-o', zip_local, '-d', fontes], check=True)
            os.remove(zip_local)
        pasta, P = f30.preparar('7b', fontes, '/content/datasets')
        assert P['tamanho'] == TAMANHO
        return pasta, 3
    raise ValueError(conj)

CTX = {}
def contexto(conj):
    if conj in CTX:
        return CTX[conj]
    pasta, canais = preparar_dados(conj)
    cfg = dict(pasta_dados=pasta, conjunto=conj, canais=canais, tamanho_img=TAMANHO, epocas=EPOCAS,
               pares_por_lote=PARES_POR_LOTE, pasta_saida=f'/content/runs/phase40/{PASTA_STC[conj]}',
               espelho=SAIDA[conj], semente_stc=SEMENTE_STC)
    C = dict(f40.CONFIG, **cfg)
    os.makedirs(C['pasta_saida'], exist_ok=True)
    caminhos, idx_tr, idx_va, idx_te = f40.dividir(C)
    capas = f40.carregar_capas(caminhos, C)
    sim = [{'nome': 'HILL', 'tipo': 'hill'}, {'nome': 'hibrido', 'tipo': 'custo', 'ckpt': CKPT[conj]}]
    stc = [{'nome': 'HILL_stc', 'tipo': 'stc', 'base': 'hill'},
           {'nome': 'hibrido_stc', 'tipo': 'stc', 'base': 'custo', 'ckpt': CKPT[conj]}]
    CTX[conj] = dict(cfg=cfg, C=C, capas=capas, idx_te=idx_te, sim=sim, stc=stc,
                     cenas=f40.grupos_por_cena(C) if conj != 'boss' else None)
    print(f'{conj}: {len(capas)} portadoras {tuple(capas.shape[1:])} | teste {len(idx_te)}')
    return CTX[conj]
"""

COPIAR_DEF = r"""
import csv
def ler(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))

def chave(l):
    return (l['conjunto'], int(l['tamanho']), l['metodo'], f"{float(l['bpp']):g}", l['detector'], int(l['semente']))

def copiar_simulados(conj, n_capas):
    origem, saida = ORIGEM[conj], SAIDA[conj]
    tab_o, tab_d = os.path.join(origem, 'resultados_fase40.csv'), os.path.join(saida, 'resultados_fase40.csv')
    linhas_o, linhas_d = ler(tab_o), ler(tab_d)
    ja = {chave(l) for l in linhas_d}
    novas = []
    for l in linhas_o:
        if (l['metodo'] in ('HILL', 'hibrido') and int(l['tamanho']) == TAMANHO and l['detector'] in DETECTORES
                and int(l['semente']) in SEMENTES and float(l['bpp']) in CARGAS
                and int(float(l['epocas'])) == EPOCAS and chave(l) not in ja):
            if float(l['pe_val']) > 0.45 or int(float(l['epoca_escolhida'])) <= 2:
                print(f"[copia ] IGNORADO (inválido): {l['metodo']} @ {l['bpp']} {l['detector']} s{l['semente']}")
                continue
            novas.append(l)
            rel = f40.nome_notas(l['metodo'], float(l['bpp']), l['detector'], int(l['semente']))
            os.makedirs(os.path.join(saida, 'notas'), exist_ok=True)
            shutil.copy2(os.path.join(origem, rel), os.path.join(saida, rel))
    if novas:
        campos = list(linhas_o[0])
        with open(tab_d, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=campos, extrasaction='ignore'); w.writeheader(); w.writerows(linhas_d + novas)
    for l in novas:
        print(f"[copia ] {conj} {l['metodo']} @ {l['bpp']} {l['detector']} s{l['semente']}: P_E {float(l['pe']):.4f}")
    for det in DETECTORES:
        for s in SEMENTES:
            for cur in glob.glob(os.path.join(origem, 'curriculo', f'{det}_*_s{s}_{n_capas}.pt')):
                dest = os.path.join(saida, 'curriculo', os.path.basename(cur))
                if not os.path.exists(dest):
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(cur, dest)
                    print(f'[curric] {conj}: copiado (mesmo detector inicial do simulado):', os.path.basename(cur))
    tem = ja | {chave(l) for l in novas}
    faltam = [(m, b, d, s) for m in ('HILL', 'hibrido') for b in CARGAS for d in DETECTORES for s in SEMENTES
              if (conj, TAMANHO, m, f'{b:g}', d, s) not in tem]
    print(f'{conj}: simulados que serão treinados aqui (não estavam válidos na origem):', faltam or 'nenhum')
"""

RESUMO_DEF = r"""
def resumir(conj):
    ctx = contexto(conj)
    print(f'\n################ {conj} ################')
    print('bootstrap por', 'cena' if ctx['cenas'] is not None else 'imagem')
    importlib.reload(f40)
    f40.resumo(SAIDA[conj], cenas=ctx['cenas'],
               comparar=(('hibrido_stc', 'HILL_stc'), ('HILL_stc', 'HILL'), ('hibrido_stc', 'hibrido')))
    print()
    for m in ctx['stc']:
        for bpp in CARGAS:
            _, info = torch.load(f45.caminho_cache(m['nome'], bpp, ctx['C'], len(ctx['capas'])))
            print(f"{m['nome']:>12} @ {bpp:g}: recuperação {info['recuperacao']:.4f} em {info['n_imagens']} imagens | "
                  f"{info['bytes_por_imagem']} bytes/imagem | taxa STC {info['taxa_stc']:.2%} × simulada "
                  f"{info['taxa_simulada']:.2%} | distorção STC/simulada {info['razao_distorcao']:.3f}")
"""

TUDO = r"""
for conj in CONJUNTOS:
    ctx = contexto(conj)
    print(f'\n################ {conj}: sanidade ################')
    for bpp in CARGAS:
        san = f45.sanidade(ctx['stc'], ctx['capas'], bpp, ctx['C'], n=32, processos=PROCESSOS)
        for nome, est in san.items():
            assert est['delta_max'] <= 1 and est['falhas'] <= 2, f'{conj} {nome}: sanidade do STC falhou: PARE'
    print(f'\n################ {conj}: corpus com STC real ################')
    for bpp in CARGAS:
        for m in ctx['stc']:
            f45.gerar_corpus_stc(m, ctx['capas'], ctx['idx_te'], bpp, ctx['C'], processos=PROCESSOS)
    copiar_simulados(conj, len(ctx['capas']))
    print(f'\n################ {conj}: medida ################')
    f40.rodar(ctx['sim'] + ctx['stc'], cargas=CARGAS, detectores=DETECTORES, sementes=SEMENTES, cfg=ctx['cfg'])
    resumir(conj)
    del CTX[conj]
"""

RESUMO = r"""
for conj in CONJUNTOS:
    resumir(conj)
print('Leitura: HILL_stc − HILL mede o custo da codificação real; hibrido_stc − HILL_stc tem de ficar perto do')
print('ΔP_E simulado (hibrido − HILL). Se ficar, os números da Fase 4.0 valem para embutimento real.')
"""


def main():
    cells = [md(INTRO), md("## 0. Configuração"), code(CONFIG),
             md("## 1. GPU"), code(GPU),
             md("## 2. Google Drive"), code(DRIVE),
             md("## 3. Código\nInstala `timm`, compila o STC (pySTC do GitHub, commit fixo; o pacote do PyPI vem sem os headers) e faz um autoteste, e grava os módulos de `modelo/`."),
             code(PIP)]
    for m in MODULOS + ["fase45_stc.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("## 4. Dados e funções\nBOSS 128 e DIV2K 7b, o mesmo split da Fase 4.0."), code(DADOS),
              code(COPIAR_DEF), code(RESUMO_DEF),
              md("## 5. Tudo, conjunto por conjunto\nPara cada conjunto: sanidade em 32 imagens (aborta se a "
                 "recuperação não der 1,0 ou se |Δ| > 1), corpus com STC real em todas as imagens (aborta se alguma "
                 "não recuperar; salvo no Drive), cópia do HILL e do `hibrido` simulados (linhas, notas e currículo), "
                 "medida só dos braços STC (~35 min no BOSS, ~40 min no 7b na A100) e resumo. Deve aparecer um "
                 "`[ALERTA] ... altera 1,0x× o HILL`: é esperado, o STC muda um pouco mais que o simulador."),
              code(TUDO),
              md("## 6. Resumo de novo\nSe a sessão caiu depois da medida: rode 0-4 e esta."), code(RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "fase45_stc_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
