import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gerar_caderno_fase31_pe as c31
import gerar_caderno_fase45_stc as c45
from gerar_caderno_fase40 import GPU, MODULOS, RAIZ, code, md

INTRO = r"""
# 3ª semente do DIV2K (1236) e depois STC real, em um único caderno
Executar tudo e deixar. Duas partes, em sequência:

**Parte A — 3ª semente no DIV2K.** Semente 1236, `srnet_cur`, HILL × `hibrido`, 0,4 e 0,2 bpp, 60 épocas, em
128² (7b) e 256² (7c). O currículo da semente nova é treinado do zero. No fim, o resumo por tamanho (bootstrap por
cena) e a comparação bpp fixo × root rate, agora com 3 sementes no `srnet_cur`. ~1h20 em 128² e ~2h em 256² na A100.

**Parte B — STC real (Fase 4.5).** BOSS 128 e DIV2K 7b: sanidade, corpus com STC real (aborta se alguma imagem não
recuperar a mensagem), cópia do HILL e do `hibrido` simulados, medida só dos braços STC e resumo. ~1h30 no total.

Retomável: se a sessão cair, rode tudo de novo; o que já está nas tabelas do Drive é pulado.
"""

CONFIG_A = c31.CONFIG_DIV2K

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

NOVA = c31.NOVA_SEMENTE.replace("TAMANHOS_NOVA = [128]", "TAMANHOS_NOVA = [128, 256]")
assert "TAMANHOS_NOVA = [128, 256]" in NOVA


def main():
    cells = [md(INTRO), md("## 0. GPU"), code(GPU),
             md("## 1. Código\nInstala `timm`, compila o STC (pySTC do GitHub, commit fixo; o pacote do PyPI vem sem os headers) e faz um autoteste, e grava os módulos de `modelo/`."),
             code(PIP)]
    for m in MODULOS + ["fase45_stc.py"]:
        corpo = open(os.path.join(RAIZ, "modelo", m), encoding="utf-8").read()
        cells.append(code(f"%%writefile {m}\n{corpo}"))
    cells += [md("# Parte A — 3ª semente no DIV2K"),
              md("## A0. Configuração"), code(CONFIG_A),
              md("## A1. Google Drive"), code(c31.DRIVE),
              md("## A2. Dados (DIV2K, recortes de 128 e 256)"), code(c31.DADOS),
              md("## A3. Semente 1236 em 128² e 256²\nNo fim, confere se o detector aprendeu em cada treino."),
              code(NOVA),
              md("## A4. Resumo por tamanho (3 sementes no `srnet_cur`)"), code(c31.RESUMO),
              md("## A5. Comparação entre tamanhos"), code(c31.COMPARA),
              md("# Parte B — STC real (Fase 4.5)"),
              md("## B0. Configuração"), code(c45.CONFIG),
              md("## B1. Google Drive"), code(c45.DRIVE),
              md("## B2. Dados e funções"), code(c45.DADOS), code(c45.COPIAR_DEF), code(c45.RESUMO_DEF),
              md("## B3. Tudo, conjunto por conjunto\nSanidade (aborta se |Δ| > 1 ou se mais de 2 das 32 imagens falharem), "
                 "corpus com STC real, cópia dos simulados, medida dos braços STC e resumo. Deve aparecer um "
                 "`[ALERTA] ... altera 1,0x× o HILL`: é esperado."),
              code(c45.TUDO),
              md("## B4. Resumo do STC de novo\nSe a sessão caiu depois da medida: rode GPU, Código, B0-B2 e esta."),
              code(c45.RESUMO)]
    for c in cells:
        linhas = c["source"].split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + [linhas[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    destino = os.path.join(RAIZ, "notebooks", "semente1236_stc_colab.ipynb")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("gravado:", destino, f"({len(cells)} células)")


if __name__ == "__main__":
    main()
