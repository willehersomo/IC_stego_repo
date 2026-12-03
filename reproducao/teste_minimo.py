"""Teste mínimo (CPU, ~1 min, sem dataset): embute e extrai mensagens com o HILL e com o híbrido.

Para 16 portadoras de 128x128 em tons de cinza (sintéticas, ou as imagens de --pasta):
  1. calcula o mapa de custo do HILL e o do gerador híbrido treinado (pesos do Zenodo);
  2. embute 0,4 bpp com o simulador e mede taxa de alteração e PSNR;
  3. embute uma mensagem aleatória com o STC real e a extrai, conferindo bit a bit.
Grava um exemplo (cobertura, estego, alterações) em saida/teste_minimo/.

Pré-requisitos: python reproducao/compilar_stc.py  e  reproducao/pesos/gerador_hibrido_boss.pt
Uso: python reproducao/teste_minimo.py [--pasta PASTA_COM_IMAGENS] [--n 16] [--sem-hibrido] [--processos 4]
Com --pasta, passa se a mensagem for recuperada em pelo menos 99% das imagens (no artigo, as que
falham são as mais planas do conjunto: 34 de 10.000 no HILL e 3 no híbrido).
"""
import argparse
import glob
import os
import pathlib
import sys

AQUI = pathlib.Path(__file__).resolve().parent
for p in (AQUI / "_stc" / "pySTC", AQUI.parent / "modelo"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ["PYTHONPATH"] = os.pathsep.join([str(AQUI / "_stc" / "pySTC"), str(AQUI.parent / "modelo"),
                                            os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402
import torch  # noqa: E402

PESOS = AQUI / "pesos" / "gerador_hibrido_boss.pt"
SAIDA = AQUI / "saida" / "teste_minimo"
BPP = 0.4


def portadoras_sinteticas(n, tam=128, semente=0):
    """Texturas com regiões lisas e rugosas (ruído filtrado em várias escalas + gradiente + ruído de sensor)."""
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(semente)
    imgs = []
    for i in range(n):
        x = torch.zeros(1, 1, tam, tam)
        for escala in (2, 4, 8, 16):
            r = torch.randn(1, 1, tam // escala, tam // escala, generator=g)
            x += F.interpolate(r, size=(tam, tam), mode="bilinear", align_corners=False) * escala
        mascara = torch.linspace(0, 1, tam).view(1, 1, 1, tam) ** (1 + i % 3)
        x = x / x.std()
        x = 128 + 30 * x * (0.2 + mascara) + 40 * (torch.linspace(-1, 1, tam).view(1, 1, tam, 1))
        x = x + 1.5 * torch.randn(x.shape, generator=g)      # ruído de sensor, como em fotos reais
        imgs.append(x.clamp(5, 250).round().to(torch.uint8)[0])
    return torch.stack(imgs)


def portadoras_da_pasta(pasta, n, tam=128):
    """As n primeiras imagens da pasta, preparadas como no artigo (redimensiona e recorta o centro)."""
    import fase0_codificador_decodificador as base
    arqs = sorted(sum((glob.glob(os.path.join(pasta, f"*.{e}")) for e in ("pgm", "png", "jpg", "bmp")), []))[:n]
    if not arqs:
        sys.exit(f"nenhuma imagem em {pasta}")
    ds = base.DatasetImagens(arqs, 1, tam, treino=False)
    return torch.stack([torch.round(ds[i] * 255.0).to(torch.uint8) for i in range(len(ds))])


def psnr(x, y):
    mse = (x.double() - y.double()).pow(2).mean().item()
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))


def salvar_exemplo(capa, estego, nome):
    from PIL import Image
    SAIDA.mkdir(parents=True, exist_ok=True)
    d = estego.int() - capa.int()
    alt = np.full(capa.shape[1:] + (3,), 255, np.uint8)
    alt[d[0].numpy() == 1] = (220, 40, 40)
    alt[d[0].numpy() == -1] = (40, 90, 220)
    lado = np.concatenate([np.repeat(capa[0].numpy()[..., None], 3, 2),
                           np.repeat(estego[0].numpy()[..., None], 3, 2), alt], 1)
    Image.fromarray(lado).resize((lado.shape[1] * 2, lado.shape[0] * 2), Image.NEAREST).save(SAIDA / nome)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pasta", help="pasta com imagens (pgm/png/jpg); padrão: portadoras sintéticas")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--sem-hibrido", action="store_true", help="testa só o HILL (sem os pesos do Zenodo)")
    ap.add_argument("--processos", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()

    import fase30_custo_wgan as f30
    import fase45_stc as f45

    capas = portadoras_da_pasta(a.pasta, a.n) if a.pasta else portadoras_sinteticas(a.n)
    print(f"[dados] {len(capas)} portadoras {tuple(capas.shape[1:])} ({'pasta ' + a.pasta if a.pasta else 'sintéticas'})")
    metodos = [{"nome": "HILL", "base": "hill"}]
    if not a.sem_hibrido:
        if not PESOS.exists():
            sys.exit(f"faltam os pesos do híbrido em {PESOS} (veja o README, seção Dependências), "
                     "ou rode com --sem-hibrido")
        metodos.append({"nome": "hibrido", "base": "custo", "ckpt": str(PESOS)})

    cfg = {"dispositivo": "cpu", "semente_stc": 1234, "canais": 1, "tamanho_img": 128}
    ok_geral = True
    for m in metodos:
        rng = torch.Generator().manual_seed(7)
        x = capas.double()
        if m["base"] == "hill":
            y = f30.estego_hill(x, BPP, rng)
        else:
            ger = f30.carregar_gerador(m["ckpt"], "cpu")
            with torch.no_grad(), f30.p_hill_em(torch.float64):
                y = f30.embutir(ger, x.float(), BPP, rng)
        y = y.float().round().clamp(0, 255).to(torch.uint8)
        taxa_sim = (y != capas).float().mean().item()
        estego, est, falhas = f45.embutir_stc(m, capas, range(len(capas)), BPP, cfg, processos=a.processos,
                                              log=lambda *_: None)
        ok = est["recuperacao"] >= (1.0 if not a.pasta else 0.99) and est["delta_max"] <= 1
        ok_geral &= ok
        print(f"[{m['nome']:>7}] simulado: taxa {taxa_sim:.2%}, PSNR {psnr(capas, y):.2f} dB | "
              f"STC real: {est['bytes_por_imagem']} bytes/imagem, mensagem recuperada em "
              f"{est['recuperacao']:.0%} das imagens, taxa {est['taxa_stc']:.2%}, PSNR {psnr(capas, estego):.2f} dB, "
              f"|Δ| máx {est['delta_max']}  ->  {'OK' if ok else 'FALHOU'}")
        salvar_exemplo(capas[0], estego[0], f"exemplo_{m['nome']}.png")
    print(f"[saida] exemplos (cobertura | estego | alterações) em {SAIDA}")
    print("TESTE MÍNIMO: " + ("PASSOU" if ok_geral else "FALHOU"))
    sys.exit(0 if ok_geral else 1)


if __name__ == "__main__":
    main()
