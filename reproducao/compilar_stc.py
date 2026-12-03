"""Baixa e compila o STC (Syndrome-Trellis Codes) usado na inserção real (Fase 4.5).

Clona o pySTC (github.com/daniellerch/pySTC) num commit fixo, restaura a repartição da mensagem
entre as camadas de bits pela entropia (o original divide ao meio), acrescenta as funções
ic_hide/ic_unhide e compila a biblioteca compartilhada. Ao final roda um autoteste: embute
6.552 bits numa portadora aleatória de 128x128 e confere a extração bit a bit.

Requer: git, g++ e os headers do Boost (Debian/Ubuntu: apt install g++ git libboost-dev).
Uso:    python reproducao/compilar_stc.py          (grava em reproducao/_stc/pySTC)
"""
import ctypes
import glob
import os
import pathlib
import subprocess
import sys
import sysconfig

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
PASTA = AQUI / "_stc"
REPO_STC = PASTA / "pySTC"
URL_STC = "https://github.com/daniellerch/pySTC"
COMMIT_STC = "9bad216cd74f08d6b5f2655307abb191613d4bcb"

ORIGINAL = "num_msg_bits[1] = (uint) (message_length/2 /*+ message_length%2*/ ); // XXX"
CORRIGIDO = ("num_msg_bits[1] = std::min( m_actual, (uint) floor( binary_entropy_array( "
             "cover_length, p20 ) ) );")
FUNCOES = """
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
"""


def compilar():
    PASTA.mkdir(exist_ok=True)
    if not REPO_STC.is_dir():
        subprocess.run(["git", "clone", "-q", URL_STC, str(REPO_STC)], check=True)
    subprocess.run(["git", "-C", str(REPO_STC), "checkout", "-q", "-f", COMMIT_STC], check=True)
    d = REPO_STC / "pystc"
    ml = d / "stc_ml_c.cpp"
    cpp = ml.read_text()
    if cpp.count(ORIGINAL) != 1:
        sys.exit("pySTC diferente do esperado (stc_ml_c.cpp): PARE")
    ml.write_text(cpp.replace(ORIGINAL, CORRIGIDO))
    with open(d / "stc_interface.cpp", "a") as f:
        f.write(FUNCOES)
    for so in glob.glob(str(d / "stc_extension.*.so")):
        os.remove(so)
    fontes = ["common.cpp", "stc_embed_c.cpp", "stc_extract_c.cpp", "stc_interface.cpp", "stc_ml_c.cpp"]
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++11", "-Wno-narrowing", "-w", f"-I{d}",
                    "-I" + sysconfig.get_paths()["include"]] + [str(d / f) for f in fontes]
                   + ["-o", str(d / "stc_extension.ic2.so")], check=True)


def autoteste():
    sys.path.insert(0, str(REPO_STC))
    import pystc
    lib = pystc.stc
    P = ctypes.POINTER
    lib.ic_hide.argtypes = [ctypes.c_uint, P(ctypes.c_int), P(ctypes.c_float), ctypes.c_uint,
                            P(ctypes.c_ubyte), P(ctypes.c_int), P(ctypes.c_uint)]
    lib.ic_unhide.argtypes = [ctypes.c_uint, P(ctypes.c_int), ctypes.c_uint, ctypes.c_uint, P(ctypes.c_ubyte)]
    rng = np.random.default_rng(0)
    n = 128 * 128
    capa = rng.integers(1, 255, n).astype(np.int32)
    custo = np.zeros((n, 3), np.float32)
    custo[:, 0] = custo[:, 2] = rng.uniform(0.1, 10, n)
    custo[: n // 2, 0] = custo[: n // 2, 2] = 1e7
    bits = rng.integers(0, 2, 6552).astype(np.uint8)
    st, nb, out = np.zeros(n, np.int32), np.zeros(2, np.uint32), np.zeros(bits.size, np.uint8)

    def pt(a, t):
        return a.ctypes.data_as(P(t))
    assert lib.ic_hide(n, pt(capa, ctypes.c_int), pt(custo, ctypes.c_float), bits.size, pt(bits, ctypes.c_ubyte),
                       pt(st, ctypes.c_int), pt(nb, ctypes.c_uint)) == 0, "STC falhou ao embutir"
    assert int(nb.sum()) == bits.size, f"STC embutiu {int(nb.sum())} de {bits.size} bits"
    assert lib.ic_unhide(n, pt(st, ctypes.c_int), int(nb[0]), int(nb[1]), pt(out, ctypes.c_ubyte)) == 0
    assert np.array_equal(out, bits), "STC não recuperou a mensagem"
    assert np.abs(st - capa).max() <= 1, "STC alterou pixel em mais de 1"
    print(f"[stc] compilado ({COMMIT_STC[:7]}) em {REPO_STC}; autoteste OK: "
          f"{bits.size} bits embutidos e recuperados, {(st != capa).mean():.2%} dos pixels alterados")


if __name__ == "__main__":
    compilar()
    autoteste()
