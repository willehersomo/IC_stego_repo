import ast
import json
import re
import sys
import textwrap

from tirar_comentarios import _mascarar, tirar

LARGURA = 110


def _primeira_frase(doc):
    paragrafo = " ".join(l.strip() for l in doc.strip().split("\n\n")[0].splitlines())
    m = re.search(r"(?<!\bex\.)(?<!\bvs\.)(?<=[.!?])\s", paragrafo)
    frase = paragrafo[:m.start()] if m else paragrafo
    return frase.rstrip(":;").rstrip() + ("." if frase[-1:] not in ".!?" else "")


def _docstrings(arvore):
    for no in ast.walk(arvore):
        if isinstance(no, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            corpo = no.body
            if (corpo and isinstance(corpo[0], ast.Expr) and isinstance(corpo[0].value, ast.Constant)
                    and isinstance(corpo[0].value.value, str)):
                yield corpo[0]


def enxugar_docstrings(fonte):
    linhas = fonte.splitlines(keepends=True)
    arvore = ast.parse("".join(_mascarar(linhas)))
    for no in sorted(_docstrings(arvore), key=lambda n: -n.lineno):
        doc = no.value.value
        if "\n" not in doc.strip():
            continue
        ini, fim = no.lineno - 1, no.end_lineno
        recuo = linhas[ini][:len(linhas[ini]) - len(linhas[ini].lstrip())]
        texto = _primeira_frase(doc).replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
        partes = textwrap.wrap(texto, LARGURA - len(recuo) - 6)
        if len(partes) == 1:
            novo = [f'{recuo}"""{partes[0]}"""\n']
        else:
            novo = [f'{recuo}"""{partes[0]}\n'] + [f"{recuo}{p}\n" for p in partes[1:-1]] + \
                   [f'{recuo}{partes[-1]}"""\n']
        linhas[ini:fim] = novo
    return "".join(linhas)


def _sem_docs(fonte):
    arvore = ast.parse("".join(_mascarar(fonte.splitlines(keepends=True))))
    for no in _docstrings(arvore):
        no.value.value = ""
    return ast.dump(arvore)


def enxugar(fonte):
    if fonte.startswith("%%writefile"):
        cab, corpo = fonte.split("\n", 1)
        return cab + "\n" + enxugar(corpo)
    nova = tirar(enxugar_docstrings(fonte))
    assert _sem_docs(fonte) == _sem_docs(nova), "o código mudou"
    return nova


def processar(caminho):
    if caminho.endswith(".py"):
        fonte = open(caminho, encoding="utf-8").read()
        nova = enxugar(fonte)
        open(caminho, "w", encoding="utf-8").write(nova)
        print(f"{caminho}: {len(fonte.splitlines())} -> {len(nova.splitlines())} linhas")
        return
    nb = json.load(open(caminho, encoding="utf-8"))
    antes = depois = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        fonte = "".join(c["source"])
        nova = enxugar(fonte)
        antes += len(fonte.splitlines())
        depois += len(nova.splitlines())
        linhas = nova.split("\n")
        c["source"] = [l + "\n" for l in linhas[:-1]] + ([linhas[-1]] if linhas[-1] else [])
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{caminho}: {antes} -> {depois} linhas de código")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        processar(c)
