"""Reivindicação R2: treina esteganalisadores do zero e mede o ΔP_E do híbrido contra o HILL (GPU).

Usa o gerador híbrido publicado (reproducao/pesos/gerador_hibrido_boss.pt) e o BOSSBase 1.01.
Para cada semente: gera os estegos do HILL e do híbrido a 0,4 bpp (simulador), treina uma SRNet
com currículo de carga para cada método (8.500 pares de treino, 1.000 de validação) e mede o P_E
nas 500 imagens de teste. No fim imprime P_E, ΔP_E e o IC 95% por bootstrap pareado.

Tempo (1 semente, 20 épocas): ~15 min numa A100/L4, ~40 min numa T4. CPU não é viável.
Uso:
  python reproducao/rodar_pe.py --bossbase PASTA/BOSSbase_1.01                 # 1 semente, 20 épocas
  python reproducao/rodar_pe.py --bossbase PASTA --sementes 1234 1235 1236      # Tabela 5, linha SRNet 20 ép.
  python reproducao/rodar_pe.py --bossbase PASTA --epocas 60 --cargas 0.4 0.2   # Tabela 5, linha SRNet 60 ép.
  python reproducao/rodar_pe.py --bossbase PASTA --rapido                       # só confere o encadeamento (CPU)
A execução é retomável: rodar de novo com a mesma --saida pula as combinações já medidas.
"""
import argparse
import csv
import pathlib
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "modelo"))

import fase40_pe as f40  # noqa: E402

PESOS = AQUI / "pesos" / "gerador_hibrido_boss.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bossbase", required=True, help="pasta com os 10.000 .pgm do BOSSBase 1.01")
    ap.add_argument("--sementes", type=int, nargs="+", default=[1234])
    ap.add_argument("--cargas", type=float, nargs="+", default=[0.4])
    ap.add_argument("--detectores", nargs="+", default=["srnet_cur"], choices=["srnet_cur", "effnet"])
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--saida", default=str(AQUI / "saida" / "r2_boss"))
    ap.add_argument("--rapido", action="store_true",
                    help="400 imagens e 1 época: só verifica que tudo roda (o P_E não tem significado)")
    a = ap.parse_args()
    if not PESOS.exists():
        sys.exit(f"faltam os pesos do híbrido em {PESOS} (veja o README, seção Dependências)")

    metodos = [{"nome": "HILL", "tipo": "hill"},
               {"nome": "hibrido", "tipo": "custo", "ckpt": str(PESOS)}]
    cfg = dict(pasta_dados=a.bossbase, conjunto="boss", canais=1, tamanho_img=128, epocas=a.epocas,
               pasta_saida=a.saida, salvar_pesos=False)
    if a.rapido:
        cfg.update(max_imagens=400, n_val_detector=60, epocas=1, epocas_curriculo=1, pares_por_lote=8)
        a.saida = cfg["pasta_saida"] = str(pathlib.Path(a.saida).with_name("r2_rapido"))
    f40.rodar(metodos, cargas=a.cargas, detectores=a.detectores, sementes=a.sementes, cfg=cfg)
    linhas = f40.resumo(a.saida, comparar=())
    if linhas:
        with open(pathlib.Path(a.saida) / "resumo_fase40.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0]))
            w.writeheader()
            w.writerows(linhas)
        print("resumo em", pathlib.Path(a.saida) / "resumo_fase40.csv")


if __name__ == "__main__":
    main()
