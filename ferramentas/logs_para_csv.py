import argparse
import csv
import json
import os
import re

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NOTEBOOKS = [
    ("notebooks/fase2_colab.ipynb", "runs/phase2_bossbase/train_colab.log"),
]

FONTES = [
    ("runs/phase0_bossbase/train_colab.log", "runs/phase0_bossbase", "phase0_bossbase"),
    ("runs/logs_brutos/phase0_bossbase.log", "runs/phase0_local_cpu", "phase0_local_cpu"),
    ("runs/phase2_bossbase/train_colab.log", "runs/phase2_bossbase",  "phase2_bossbase"),
    ("runs/logs_brutos/sweep_lambda.log",    "runs/sweep",            "sweep_lambda"),
]

def extrair_ipynb(caminho):
    with open(caminho, encoding="utf-8") as f:
        nb = json.load(f)
    partes = []
    for celula in nb.get("cells", []):
        if celula.get("cell_type") != "code":
            continue
        for saida in celula.get("outputs", []):
            texto = saida.get("text") or (saida.get("data") or {}).get("text/plain") or ""
            partes.append("".join(texto) if isinstance(texto, list) else str(texto))
    return "\n".join(partes)


RE_EPOCA = re.compile(r"\[\s*(treino|val)\s*\]\s+época\s+(\d+)\s+(.*)$")
RE_PAR = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?)")
RE_BRACO = re.compile(r"=+\s*lambda_image\s*=\s*([\d.]+)\s*=+")

RENOMEAR = {"bit_acc": "acuracia_bits", "W": "w_dist"}


def normalizar(chave):
    return RENOMEAR.get(chave, chave)


def ler_log(caminho):
    treino, val = [], []
    braco = None
    with open(caminho, encoding="utf-8", errors="replace") as f:
        for linha in f:
            m_braco = RE_BRACO.search(linha)
            if m_braco:
                braco = m_braco.group(1)
                continue
            m = RE_EPOCA.search(linha)
            if not m:
                continue
            tipo, epoca, resto = m.group(1), int(m.group(2)), m.group(3)
            registro = {"epoca": epoca}
            if braco is not None:
                registro["lambda_imagem"] = braco
            for chave, valor in RE_PAR.findall(resto):
                registro[normalizar(chave)] = valor
            (treino if tipo == "treino" else val).append(registro)
    return treino, val


def gravar(linhas, destino, ordem_inicial=("epoca", "lambda_imagem")):
    if not linhas:
        return None
    colunas = [c for c in ordem_inicial if any(c in l for l in linhas)]
    for l in linhas:
        for c in l:
            if c not in colunas:
                colunas.append(c)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with open(destino, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas, restval="")
        escritor.writeheader()
        escritor.writerows(linhas)
    return destino, len(linhas), colunas


RESUMO_FONTES = [
    ("Fase 0 (BOSSBase, GPU)",      "runs/phase0_bossbase/metricas_val.csv"),
    ("Fase 0 (local, CPU, 2k img)", "runs/phase0_local_cpu/metricas_val.csv"),
    ("Fase 2 (WGAN-GP)",            "runs/phase2_bossbase/metricas_val.csv"),
    ("Fase 2.5 (Fase 0, residual)", "runs/phase0_residual/metricas_val.csv"),
    ("Fase 2.5 (Fase 2, residual)", "runs/phase2_residual/metricas_val.csv"),
    ("Fase 3 (SRNet no laço)",      "runs/phase3_bossbase/metricas_val.csv"),
    ("Fase 3 (sanidade, 3 ép.)",    "runs/phase3_sanidade/metricas_val.csv"),
]


def resumir():
    linhas = []
    for rotulo, rel in RESUMO_FONTES:
        caminho = os.path.join(RAIZ, rel)
        if not os.path.exists(caminho):
            continue
        with open(caminho, encoding="utf-8") as f:
            dados = [r for r in csv.DictReader(f)]
        if not dados:
            continue
        num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None
        com_psnr = [r for r in dados if num(r, "psnr") is not None]
        melhor = dados[-1]
        for r in com_psnr:
            if melhor.get("psnr") in (None, "") or num(r, "psnr") >= num(melhor, "psnr"):
                melhor = r
        ult = [r for r in dados[-10:] if num(r, "psnr") is not None]
        media = lambda k, rs: (sum(num(r, k) for r in rs) / len(rs)) if rs else ""
        linhas.append({
            "run": rotulo,
            "epocas": len(dados),
            "melhor_epoca": melhor["epoca"],
            "acuracia_bits": melhor.get("acuracia_bits", ""),
            "psnr": melhor.get("psnr", ""),
            "ssim": melhor.get("ssim", ""),
            "auc_srnet": melhor.get("auc_srnet", ""),
            "psnr_medio_10_ultimas": round(media("psnr", ult), 2) if ult else "",
            "epocas_psnr_maior_igual_35": sum(1 for r in com_psnr if num(r, "psnr") >= 35),
            "fonte": rel,
        })
    return linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listar", action="store_true", help="não grava, só mostra")
    args = ap.parse_args()

    for nb_rel, log_rel in NOTEBOOKS:
        nb = os.path.join(RAIZ, nb_rel)
        if not os.path.exists(nb):
            print(f"[pular] {nb_rel} não existe")
            continue
        texto = extrair_ipynb(nb)
        if not texto.strip():
            print(f"[pular] {nb_rel} está sem outputs salvos")
            continue
        destino = os.path.join(RAIZ, log_rel)
        if args.listar:
            print(f"[ipynb] {nb_rel} -> {log_rel} ({len(texto.splitlines())} linhas)")
            continue
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        with open(destino, "w", encoding="utf-8") as f:
            f.write(texto)
        print(f"[ipynb] {nb_rel} -> {log_rel} ({len(texto.splitlines())} linhas)")

    for log_rel, saida_rel, rotulo in FONTES:
        log = os.path.join(RAIZ, log_rel)
        if not os.path.exists(log):
            print(f"[pular] {log_rel} não existe")
            continue
        treino, val = ler_log(log)
        print(f"\n### {rotulo}  ({log_rel})")
        for linhas, nome in ((treino, "metricas_treino.csv"), (val, "metricas_val.csv")):
            if not linhas:
                print(f"    {nome:<22} nenhuma linha encontrada")
                continue
            destino = os.path.join(RAIZ, saida_rel, nome)
            if args.listar:
                print(f"    {nome:<22} {len(linhas):>4} linhas  colunas={sorted(linhas[0])}")
                continue
            _, n, colunas = gravar(linhas, destino)
            print(f"    {nome:<22} {n:>4} linhas -> {os.path.relpath(destino, RAIZ)}")
            print(f"    {'':<22}      colunas: {', '.join(colunas)}")

    linhas = resumir()
    if linhas and not args.listar:
        destino = os.path.join(RAIZ, "runs/resumo_fases.csv")
        gravar(linhas, destino, ordem_inicial=("run", "epocas", "melhor_epoca"))
        print(f"\n### resumo consolidado -> {os.path.relpath(destino, RAIZ)} ({len(linhas)} runs)")
        for l in linhas:
            print(f"    {l['run']:<28} ép {l['melhor_epoca']:>3}/{l['epocas']:<3} "
                  f"psnr {l['psnr']:>5}  (méd 10 últimas {l['psnr_medio_10_ultimas']})  "
                  f"acc {l['acuracia_bits']}")


if __name__ == "__main__":
    main()
