"""Recalcula as tabelas de P_E do artigo a partir das notas por imagem salvas (CPU, ~2 min).

Para cada rodada em resultados/phase40/ lê resultados_fase40.csv (P_E por semente) e
notas/*.npy (pontuação do detector em cada imagem de teste), refaz o ΔP_E contra o HILL e o
IC 95% por bootstrap pareado (por imagem no BOSSBase, por cena no DIV2K) e grava
saida/resumo_<rodada>.csv. No fim, imprime as Tabelas 5, 6 e 7 do artigo e os valores da Figura 8.

Uso:  python reproducao/resumir.py [--reamostras 1000]
"""
import argparse
import contextlib
import csv
import io
import pathlib
import sys

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "modelo"))
import fase40_pe as f40  # noqa: E402

RES = AQUI / "resultados" / "phase40"
CENAS = AQUI / "resultados" / "cenas"
SAIDA = AQUI / "saida"

# rodada: (descrição, arquivo de cenas do DIV2K ou None, comparações pareadas extras)
RODADAS = {
    "boss": ("BOSSBase 128, SRNet e EfficientNet, 20 épocas, 3 sementes", None, (("hibrido", "so_bce"),)),
    "boss_longo60": ("BOSSBase 128, SRNet 60 épocas, 2 sementes, métodos de referência", None, ()),
    "boss_t256_longo60": ("BOSSBase 256, SRNet 60 épocas, 2 sementes", None, ()),
    "boss_stc": ("BOSSBase 128, STC real, SRNet 60 épocas, 1 semente", None, (("hibrido_stc", "HILL_stc"),)),
    "7b": ("DIV2K 128, SRNet e EfficientNet, 20 épocas, 3 sementes", "cenas_teste_7b.npy", (("hibrido", "so_bce"),)),
    "7b_longo60": ("DIV2K 128, SRNet 60 épocas, 3 sementes", "cenas_teste_7b.npy", ()),
    "7c_longo60": ("DIV2K 256, SRNet 60 épocas, 3 sementes", "cenas_teste_7c.npy", ()),
    "7b_stc": ("DIV2K 128, STC real, SRNet 60 épocas, 1 semente", "cenas_teste_7b.npy", (("hibrido_stc", "HILL_stc"),)),
}


def resumir(reamostras):
    SAIDA.mkdir(exist_ok=True)
    todas = {}
    for nome, (desc, cenas, comparar) in RODADAS.items():
        grupos = np.load(CENAS / cenas) if cenas else None
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            linhas = f40.resumo(str(RES / nome), reamostras=reamostras, cenas=grupos, comparar=comparar)
        (SAIDA / f"resumo_{nome}.log").write_text(buf.getvalue(), encoding="utf-8")
        with open(SAIDA / f"resumo_{nome}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0]))
            w.writeheader()
            w.writerows(linhas)
        todas[nome] = linhas
        print(f"[ok] {nome:<18} {desc}  ->  saida/resumo_{nome}.csv")
    return todas


def achar(linhas, metodo, bpp, detector="srnet_cur", tamanho=None):
    for l in linhas:
        if (l["metodo"] == metodo and abs(float(l["bpp"]) - bpp) < 1e-9 and l["detector"] == detector
                and (tamanho is None or int(l["tamanho"]) == tamanho)):
            return l
    return None


def v(x, sinal=False):
    from decimal import ROUND_HALF_UP, Decimal
    d = Decimal(f"{x:.6f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return (f"{d:+}" if sinal else f"{d}").replace(".", ",").replace("-", "−")


def delta(l):
    return f"{v(l['delta_pe'], True)} [{v(l['ic_baixo'])}; {v(l['ic_alto'])}]" if l else "--"


def imprimir(t):
    print("\nTabela 5 - ΔP_E do híbrido contra o HILL [IC 95%]")
    for conj, nome_r, dets in (("BOSSBase", "boss", ("srnet_cur", "effnet")),
                               ("DIV2K", "7b", ("srnet_cur", "effnet_cur"))):
        for det in dets:
            a, b = achar(t[nome_r], "hibrido", 0.4, det), achar(t[nome_r], "hibrido", 0.2, det)
            print(f"  {conj:<9}{det:<11} 20 ép.  0,4: {delta(a):<26} 0,2: {delta(b)}")
    for conj, nome_r in (("BOSSBase", "boss_longo60"), ("DIV2K", "7b_longo60")):
        a, b = achar(t[nome_r], "hibrido", 0.4), achar(t[nome_r], "hibrido", 0.2)
        print(f"  {conj:<9}{'srnet_cur':<11} 60 ép.  0,4: {delta(a):<26} 0,2: {delta(b)}")

    print("\nFigura 8 (linhas SRNet 60 ép.) - P_E do HILL e do híbrido por tamanho e carga")
    for conj, tam, nome_r, cargas in (("BOSSBase", 128, "boss_longo60", (0.4, 0.2)),
                                      ("BOSSBase", 256, "boss_t256_longo60", (0.4, 0.2, 0.0625)),
                                      ("DIV2K", 128, "7b_longo60", (0.4, 0.2)),
                                      ("DIV2K", 256, "7c_longo60", (0.4, 0.2))):
        for b in cargas:
            h, x = achar(t[nome_r], "HILL", b), achar(t[nome_r], "hibrido", b)
            print(f"  {conj:<9}{tam:<5}{str(b).replace('.', ','):<7} HILL {v(h['pe_media'])}  "
                  f"híbrido {v(x['pe_media'])}  ΔP_E {delta(x)}")

    print("\nTabela 6 - inserção real com STC a 0,4 bpp (SRNet, 60 épocas, 1 semente)")
    for conj, nome_r in (("BOSSBase", "boss_stc"), ("DIV2K", "7b_stc")):
        for m in ("HILL", "hibrido"):
            s, c = achar(t[nome_r], m, 0.4), achar(t[nome_r], f"{m}_stc", 0.4)
            print(f"  {conj:<9}{m:<8} P_E simulado {v(s['pe_media'])}  P_E STC {v(c['pe_media'])}  "
                  f"taxa STC {c['taxa']:.2%}")
        d = achar(t[nome_r], "hibrido_stc-HILL_stc", 0.4)
        print(f"  {conj:<9}híbrido − HILL, ambos com STC: {delta(d)}")

    print("\nTabela 7 - P_E dos métodos de referência (BOSSBase 128)")
    nomes = (("lsb_subst", "LSB por substituição"), ("unif", "±1 uniforme"), ("utgan", "custo do zero"),
             ("suniward", "S-UNIWARD"), ("HILL", "HILL"), ("hibrido", "híbrido"),
             ("stegs2gan", "STEGS2GAN"), ("denso", "denso (Fase 2)"))
    print(f"  {'':<22}{'SRNet 0,4':>10}{'0,2':>8}{'0,0625':>8}{'EffNet 0,4':>12}{'0,2':>8}")
    for m, rot in nomes:
        cel = [achar(t["boss_longo60"], m, b) for b in (0.4, 0.2, 0.0625)]
        cel += [achar(t["boss"], m, b, "effnet") for b in (0.4, 0.2)]
        txt = [v(c["pe_media"]) if c else "--" for c in cel]
        print(f"  {rot:<22}{txt[0]:>10}{txt[1]:>8}{txt[2]:>8}{txt[3]:>12}{txt[4]:>8}")
    print("\nObs.: os ICs vêm de bootstrap; os limites podem diferir do artigo em até ±0,002 (ordem de sorteio).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reamostras", type=int, default=1000)
    tabelas = resumir(ap.parse_args().reamostras)
    for linhas in tabelas.values():
        for l in linhas:
            for k in ("bpp", "pe_media", "delta_pe", "ic_baixo", "ic_alto", "taxa"):
                l[k] = float(l[k])
    imprimir(tabelas)
