import ast
import io
import json
import re
import sys
import tokenize

MAGICA = re.compile(r"^\s*[!%]")


def _mascarar(linhas):
    out = []
    for l in linhas:
        if MAGICA.match(l):
            ind = len(l) - len(l.lstrip())
            out.append(" " * ind + "pass" + "\n")
        else:
            out.append(l)
    return out


def _tirar_da_magica(l):
    if "#" not in l or "'" in l or '"' in l:
        return l
    return l.split("#", 1)[0].rstrip() + ("\n" if l.endswith("\n") else "")


def tirar(fonte):
    linhas = fonte.splitlines(keepends=True)
    mascarado = "".join(_mascarar(linhas))
    comentarios = {}
    for tok in tokenize.generate_tokens(io.StringIO(mascarado).readline):
        if tok.type == tokenize.COMMENT:
            comentarios[tok.start[0] - 1] = tok.start[1]
    saida = []
    for i, l in enumerate(linhas):
        if MAGICA.match(l):
            saida.append(_tirar_da_magica(l))
            continue
        if i not in comentarios:
            saida.append(l)
            continue
        resto = l[:comentarios[i]].rstrip()
        if resto:
            saida.append(resto + ("\n" if l.endswith("\n") else ""))
    if saida and not fonte.endswith("\n"):
        saida[-1] = saida[-1].rstrip("\n")
    return "".join(saida)


def _ast(fonte):
    return ast.dump(ast.parse("".join(_mascarar(fonte.splitlines(keepends=True)))))


def processar(caminho):
    nb = json.load(open(caminho, encoding="utf-8"))
    antes = depois = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        fonte = "".join(c["source"])
        nova = tirar(fonte)
        assert _ast(fonte) == _ast(nova), f"{caminho}: o código mudou numa célula"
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
