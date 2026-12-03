import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xml.sax.saxutils import escape

from matplotlib.patches import Circle, Polygon, Rectangle

SAIDA = pathlib.Path(__file__).resolve().parent
PRETO = "#000000"
AMARELO = ("#fff2cc", "#d6b656")
VERDE = ("#d5e8d4", "#82b366")
LILAS = ("#e1d5e7", "#9673a6")
AZUL = ("#dae8fc", "#6c8ebf")
FONTE = "DejaVu Sans"
ESCALA = 1 / 96

plt.rcParams.update({"pdf.fonttype": 42, "font.family": FONTE})


_G = {"nos": [], "arestas": []}


def _no(x, y, w, h, t, face, borda, size, tracejada=False, giro=0, forma="rectangle", grupo=False,
        so_texto=False):
    _G["nos"].append(dict(x=x, y=y, w=w, h=h, t=t, face=face, borda=borda, size=size,
                          tracejada=tracejada, giro=giro, forma=forma, grupo=grupo, so_texto=so_texto))
    return len(_G["nos"]) - 1


def texto(ax, x, y, t, size=8.5, cor=PRETO, ha="center", va="center", rot=0, peso="normal"):
    _desenhar_texto(ax, x, y, t, size, cor, ha, va, rot, peso)
    linhas = t.split("\n")
    w = max(len(l) for l in linhas) * size * 0.62 + 4
    h = len(linhas) * size * 1.25 + 2
    x0 = x - w / 2 if ha == "center" else (x if ha == "left" else x - w)
    _no(x0, y - h / 2, w, h, t, None, cor, size, so_texto=True)


def _alvo(p):
    melhor = None
    for i, n in enumerate(_G["nos"]):
        if n["grupo"] or n["so_texto"]:
            continue
        if n["x"] - 2.5 <= p[0] <= n["x"] + n["w"] + 2.5 and n["y"] - 2.5 <= p[1] <= n["y"] + n["h"] + 2.5:
            area = n["w"] * n["h"]
            if melhor is None or area < melhor[1]:
                melhor = (i, area)
    if melhor:
        return melhor[0]
    return _no(p[0] - 0.5, p[1] - 0.5, 1, 1, "", None, None, 1, forma="rectangle")


def _aresta(pts, pontilhada, cabeca):
    a, b = _alvo(pts[0]), _alvo(pts[-1])
    _G["arestas"].append(dict(a=a, b=b, pts=list(pts), pontilhada=pontilhada, cabeca=cabeca))


CABECALHO = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:y="http://www.yworks.com/xml/graphml"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://www.yworks.com/xml/schema/graphml/1.1/ygraphml.xsd">
  <key for="graphml" id="d0" yfiles.type="resources"/>
  <key for="node" id="d1" yfiles.type="nodegraphics"/>
  <key for="edge" id="d3" yfiles.type="edgegraphics"/>
  <graph edgedefault="directed" id="G">
"""
RODAPE = """  </graph>
  <data key="d0">
    <y:Resources/>
  </data>
</graphml>
"""


def _graphml(caminho):
    px = lambda pt: max(1, int(round(pt * 96 / 72)))
    out = [CABECALHO]
    for i, n in enumerate(_G["nos"]):
        geo = f'<y:Geometry height="{n["h"]:.1f}" width="{n["w"]:.1f}" x="{n["x"]:.1f}" y="{n["y"]:.1f}"/>'
        if n["face"]:
            fill = f'<y:Fill color="{n["face"]}" transparent="false"/>'
        else:
            fill = '<y:Fill hasColor="false" transparent="false"/>'
        if n["borda"] and not n["so_texto"]:
            tipo = "dashed" if n["tracejada"] else "line"
            borda = f'<y:BorderStyle color="{n["borda"]}" type="{tipo}" width="1.0"/>'
        else:
            borda = '<y:BorderStyle hasColor="false" type="line" width="1.0"/>'
        rot = ""
        if n["t"]:
            g = f' rotationAngle="{n["giro"]}.0"' if n["giro"] else ""
            cor = n["borda"] if n["so_texto"] else PRETO
            t = escape(n["t"]).replace("\n", "&#10;")
            rot = (f'<y:NodeLabel alignment="center" autoSizePolicy="content" fontFamily="Dialog" '
                   f'fontSize="{px(n["size"])}" fontStyle="plain" hasBackgroundColor="false" '
                   f'hasLineColor="false" modelName="internal" modelPosition="c" textColor="{cor}" '
                   f'visible="true"{g}>{t}</y:NodeLabel>')
        out.append(f'    <node id="n{i}">\n      <data key="d1">\n        <y:ShapeNode>\n'
                   f'          {geo}\n          {fill}\n          {borda}\n          {rot}\n'
                   f'          <y:Shape type="{n["forma"]}"/>\n        </y:ShapeNode>\n      </data>\n'
                   f'    </node>\n')
    for i, e in enumerate(_G["arestas"]):
        na, nb = _G["nos"][e["a"]], _G["nos"][e["b"]]
        ca = (na["x"] + na["w"] / 2, na["y"] + na["h"] / 2)
        cb = (nb["x"] + nb["w"] / 2, nb["y"] + nb["h"] / 2)
        p0, p1 = e["pts"][0], e["pts"][-1]
        dobras = "".join(f'<y:Point x="{x:.1f}" y="{y:.1f}"/>' for x, y in e["pts"][1:-1])
        tipo = "dotted" if e["pontilhada"] else "line"
        alvo = "standard" if e["cabeca"] else "none"
        out.append(f'    <edge id="e{i}" source="n{e["a"]}" target="n{e["b"]}">\n      <data key="d3">\n'
                   f'        <y:PolyLineEdge>\n'
                   f'          <y:Path sx="{p0[0] - ca[0]:.1f}" sy="{p0[1] - ca[1]:.1f}" '
                   f'tx="{p1[0] - cb[0]:.1f}" ty="{p1[1] - cb[1]:.1f}">{dobras}</y:Path>\n'
                   f'          <y:LineStyle color="#000000" type="{tipo}" width="1.0"/>\n'
                   f'          <y:Arrows source="none" target="{alvo}"/>\n'
                   f'          <y:BendStyle smoothed="false"/>\n'
                   f'        </y:PolyLineEdge>\n      </data>\n    </edge>\n')
    out.append(RODAPE)
    caminho.parent.mkdir(exist_ok=True)
    caminho.write_text("".join(out), encoding="utf-8")


def tela(w, h):
    _G["nos"].clear(); _G["arestas"].clear()
    fig = plt.figure(figsize=(w * ESCALA, h * ESCALA))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    return fig, ax


def salvar(fig, nome):
    _graphml(SAIDA / "yed" / f"{nome}.graphml")
    fig.savefig(SAIDA / f"{nome}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(SAIDA / f"{nome}.png", bbox_inches="tight", pad_inches=0.02, dpi=150)
    plt.close(fig)


def _desenhar_texto(ax, x, y, t, size=8.5, cor=PRETO, ha="center", va="center", rot=0, peso="normal"):
    ax.text(x, y, t, ha=ha, va=va, fontsize=size, color=cor, rotation=rot, fontweight=peso,
            linespacing=1.15)


def caixa(ax, x, y, w, h, t, cores=None, size=8.5, tracejada=False):
    face, borda = cores or ("#ffffff", PRETO)
    ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=borda, lw=0.9, ls=(0, (4, 3)) if tracejada else "-"))
    _desenhar_texto(ax, x + w / 2, y + h / 2, t, size=size)
    _no(x, y, w, h, t, face, borda, size, tracejada=tracejada)
    return (x, y, w, h)


def termo(ax, x, y, w, h, t, size=8.5):
    return caixa(ax, x, y, w, h, t, AMARELO, size)


def camada(ax, x, y, t, verde=False, w=21, h=78, cores=None, size=7.2):
    face, borda = cores or (VERDE if verde else ("#ffffff", PRETO))
    ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=borda, lw=0.9))
    _desenhar_texto(ax, x + w / 2, y + h / 2, t, size=size, rot=90)
    _no(x, y, w, h, t, face, borda, size, giro=270)
    return (x, y, w, h)


def grupo(ax, x, y, w, h, titulo="", size=8.0, embaixo=False):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=PRETO, lw=0.9, ls=(0, (5, 4))))
    _no(x, y, w, h, "", None, PRETO, size, tracejada=True, grupo=True)
    if titulo:
        texto(ax, x + w / 2, y + h + 12 if embaixo else y - 12, titulo, size=size)


def seta(ax, pts, pontilhada=False, cabeca=True):
    _aresta(pts, pontilhada, cabeca)
    xs, ys = zip(*pts)
    ls = (0, (2, 2)) if pontilhada else "-"
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=PRETO, lw=0.9, ls=ls, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>" if cabeca else "-", color=PRETO, lw=0.9, ls=ls,
                                mutation_scale=8, shrinkA=0, shrinkB=0))


def cadeia(ax, x, y, nomes, verdes=None, gap=13, w=21, h=78, setas=True, size=7.2):
    caixas = []
    for i, n in enumerate(nomes):
        v = verdes[i] if isinstance(verdes, (list, tuple)) else bool(verdes)
        caixas.append(camada(ax, x, y, n, v, w=w, h=h, size=size))
        if setas and i < len(nomes) - 1:
            seta(ax, [(x + w, y + h / 2), (x + w + gap, y + h / 2)])
        x += w + gap
    return caixas, x - gap


def soma(ax, x, y, r=11, t="+"):
    ax.add_patch(Circle((x, y), r, fc="#ffffff", ec=PRETO, lw=0.9))
    _desenhar_texto(ax, x, y - 0.5, t, size=10)
    _no(x - r, y - r, 2 * r, 2 * r, t, "#ffffff", PRETO, 10, forma="ellipse")


def diag_pipeline():
    fig, ax = tela(800, 215)
    termo(ax, 8, 20, 92, 36, "Dados\nsecretos")
    termo(ax, 8, 112, 92, 40, "Imagem de\ncobertura")
    caixa(ax, 128, 20, 92, 36, "Espalhar ×4")
    seta(ax, [(100, 38), (128, 38)])
    gx = [(240, 70), (404, 70), (404, 142), (632, 142), (632, 205), (240, 205)]
    ax.add_patch(Polygon(gx, closed=True, fc="none", ec=PRETO, lw=0.9, ls=(0, (5, 4))))
    texto(ax, 262, 192, "Gerador", size=9, cor="#cc0000", ha="left")
    caixa(ax, 268, 96, 110, 36, "Codificador")
    seta(ax, [(220, 38), (246, 38), (246, 106), (268, 106)])
    seta(ax, [(100, 132), (246, 132), (246, 122), (268, 122)])
    caixa(ax, 488, 8, 130, 40, "Crítico C\n(Fase 2)")
    caixa(ax, 488, 72, 130, 40, "Esteganalisador S\n(Fase 3)")
    caixa(ax, 488, 156, 130, 36, "Decodificador")
    seta(ax, [(378, 114), (420, 114), (420, 28), (488, 28)])
    seta(ax, [(420, 92), (488, 92)])
    seta(ax, [(420, 114), (420, 174), (488, 174)])
    texto(ax, 450, 102, "Imagem\nstego", size=7.6)
    texto(ax, 450, 164, "Imagem\nstego", size=7.6)
    termo(ax, 668, 8, 120, 40, "Nota\n(realismo)")
    termo(ax, 668, 72, 120, 40, "Previsão\n(cobertura/stego)")
    termo(ax, 668, 156, 120, 36, "Dados extraídos\n(média 4×4)")
    for y in (28, 92, 174):
        seta(ax, [(618, y), (668, y)])
    salvar(fig, "diag_pipeline")


def diag_cod_denso():
    fig, ax = tela(900, 290)
    y, h = 90, 78
    termo(ax, 6, y + 20, 70, 38, "Imagem\nCover")
    grupo(ax, 96, y - 10, 104, h + 20, "Bloco 1")
    c1, x1 = cadeia(ax, 106, y, ["Conv2d", "BatchNorm2d", "LeakyReLU"])
    seta(ax, [(76, y + 39), (106, y + 39)])
    grupo(ax, 232, y - 10, 138, h + 20, "Bloco 2")
    c2, x2 = cadeia(ax, 242, y, ["Concat", "Conv2d", "BatchNorm2d", "LeakyReLU"])
    seta(ax, [(x1, y + 39), (242, y + 39)])
    grupo(ax, 402, y - 10, 138, h + 20, "Bloco 3")
    c3, x3 = cadeia(ax, 412, y, ["Concat", "Conv2d", "BatchNorm2d", "LeakyReLU"])
    seta(ax, [(x2, y + 39), (412, y + 39)])
    grupo(ax, 572, y - 10, 70, h + 20, "Saída (resíduo r)")
    c4, x4 = cadeia(ax, 582, y, ["Concat", "Conv2d"])
    seta(ax, [(x3, y + 39), (582, y + 39)])
    soma(ax, 680, y + 39)
    seta(ax, [(x4, y + 39), (669, y + 39)])
    caixa(ax, 710, y + 24, 48, 30, "clamp", size=7.6)
    seta(ax, [(691, y + 39), (710, y + 39)])
    termo(ax, 782, y + 20, 74, 38, "Imagem\nStego")
    seta(ax, [(758, y + 39), (782, y + 39)])
    a = x1 + 8
    seta(ax, [(a, y + 39), (a, 22), (c3[0][0] + 10, 22), (c3[0][0] + 10, y)], pontilhada=True)
    seta(ax, [(c3[0][0] + 10, 22), (c4[0][0] + 6, 22), (c4[0][0] + 6, y)], pontilhada=True)
    b = x2 + 8
    seta(ax, [(b, y + 39), (b, 36), (c4[0][0] + 15, 36), (c4[0][0] + 15, y)], pontilhada=True)
    texto(ax, (a + c3[0][0]) / 2, 10, "Conexões densas (concatenação)", size=7.4)
    termo(ax, 6, 216, 90, 38, "Dados secretos\n(espalhados)", size=7.8)
    yy = 235
    seta(ax, [(96, yy), (c2[0][0] + 10, yy), (c2[0][0] + 10, y + h)])
    seta(ax, [(c2[0][0] + 10, yy), (c3[0][0] + 10, yy), (c3[0][0] + 10, y + h)])
    seta(ax, [(c3[0][0] + 10, yy), (c4[0][0] + 10, yy), (c4[0][0] + 10, y + h)])
    seta(ax, [(40, y + 58), (40, 272), (680, 272), (680, y + 50)], pontilhada=True)
    texto(ax, 380, 264, "Skip connection global: Imagem Stego = clamp(Imagem Cover + r)", size=7.4)
    salvar(fig, "diag_cod_denso")


def diag_cod_res():
    fig, ax = tela(870, 360)
    y, h = 60, 78
    termo(ax, 4, y + 20, 64, 36, "Imagem\nCover")
    grupo(ax, 86, y - 12, 104, h + 24, "Extração de\ncaracterísticas")
    c1, x1 = cadeia(ax, 96, y, ["Conv2d", "BatchNorm2d", "LeakyReLU"])
    seta(ax, [(68, y + 38), (96, y + 38)])
    grupo(ax, 214, y - 12, 140, h + 24, "Convolução de entrada")
    c2, x2 = cadeia(ax, 224, y, ["Concat", "Conv2d", "BatchNorm2d", "LeakyReLU"])
    seta(ax, [(x1, y + 39), (224, y + 39)])
    termo(ax, 4, 168, 70, 36, "Dados\nSecretos")
    seta(ax, [(74, 186), (180, 186), (c2[0][0] + 4, y + h)])
    grupo(ax, 378, y - 12, 206, h + 24, "Bloco Residual 1")
    c3, x3 = cadeia(ax, 388, y, ["Conv2d", "BatchNorm2d", "LeakyReLU", "Conv2d", "BatchNorm2d"], verdes=True)
    seta(ax, [(x2, y + 39), (388, y + 39)])
    br1 = camada(ax, 612, y - 4, "Saída BR1 (+)", True, w=26, h=86)
    seta(ax, [(x3, y + 39), (612, y + 39)])
    s = x2 + 10
    seta(ax, [(s, y + 39), (s, 168), (625, 168), (625, y + 82)], pontilhada=True)
    texto(ax, 490, 160, "Skip connection", size=7.4)
    seta(ax, [(638, y + 39), (690, y + 39), (690, 228)])
    br = [(632, 232, "* Bloco\nResidual 2"), (472, 232, "* Bloco\nResidual 3")]
    caixa(ax, 652, 228, 82, 64, "* Bloco\nResidual 2", tracejada=True, size=7.8)
    camada(ax, 600, 220, "Saída BR2 (+)", True, w=26, h=80)
    seta(ax, [(652, 260), (626, 260)])
    caixa(ax, 492, 228, 82, 64, "* Bloco\nResidual 3", tracejada=True, size=7.8)
    seta(ax, [(600, 260), (574, 260)])
    camada(ax, 440, 220, "Saída BR3 (+)", True, w=26, h=80)
    seta(ax, [(492, 260), (466, 260)])
    seta(ax, [(690, 196), (613, 196), (613, 220)], pontilhada=True)
    texto(ax, 652, 188, "Skip connection", size=7.4)
    seta(ax, [(613, 300), (613, 318), (453, 318), (453, 300)], pontilhada=True)
    texto(ax, 533, 328, "Skip connection", size=7.4)
    grupo(ax, 360, 228, 56, 64, "Convolução\nde saída", embaixo=True)
    camada(ax, 377, 232, "Conv2d", h=56)
    seta(ax, [(440, 260), (398, 260)])
    soma(ax, 320, 260)
    seta(ax, [(377, 260), (331, 260)])
    caixa(ax, 252, 245, 46, 30, "clamp", size=7.6)
    seta(ax, [(309, 260), (298, 260)])
    termo(ax, 160, 242, 68, 36, "Imagem\nStego")
    seta(ax, [(252, 260), (228, 260)])
    seta(ax, [(36, y + 56), (36, 225), (320, 225), (320, 249)], pontilhada=True)
    texto(ax, 150, 216, "Skip connection global (x + r)", size=7.4)
    texto(ax, 200, 318, "*Blocos residuais 2 e 3 são estruturalmente\niguais ao Bloco Residual 1", size=7.4)
    salvar(fig, "diag_cod_res")


def diag_critico():
    fig, ax = tela(860, 175)
    y, h = 46, 78
    termo(ax, 4, y + 21, 66, 36, "Imagem")
    grupo(ax, 90, y - 10, 70, h + 20, "Camada inicial\n(sem normalização)", size=7.2)
    c, x = cadeia(ax, 100, y, ["Conv2d 4×4/2", "LeakyReLU"])
    seta(ax, [(70, y + 39), (100, y + 39)])
    xs = 184
    for i, (ch, rs) in enumerate([("128", "32²"), ("256", "16²"), ("512", "8²")]):
        grupo(ax, xs, y - 10, 104, h + 20, f"Bloco Conv {i + 1}")
        c2, x2 = cadeia(ax, xs + 10, y, ["Conv2d 4×4/2", "InstanceNorm2d", "LeakyReLU"])
        seta(ax, [(x, y + 39), (xs + 10, y + 39)])
        texto(ax, xs + 52, y + h + 22, f"{ch} canais · {rs}", size=7.2)
        x, xs = x2, xs + 128
    texto(ax, 125, y + h + 22, "64 canais · 64²", size=7.2)
    grupo(ax, xs, y - 10, 70, h + 20, "Camada final\n(sem ativação)", size=7.2)
    c3, x3 = cadeia(ax, xs + 10, y, ["AvgPool global", "Linear"])
    seta(ax, [(x, y + 39), (xs + 10, y + 39)])
    termo(ax, x3 + 30, y + 19, 84, 40, "Nota C(x)\n(sem sigmoide)", size=7.8)
    seta(ax, [(x3 + 10, y + 39), (x3 + 30, y + 39)])
    salvar(fig, "diag_critico")


def diag_srnet():
    fig, ax = tela(940, 200)
    y, h = 48, 78
    termo(ax, 4, y + 21, 58, 36, "Imagem")
    grupo(ax, 78, y - 10, 104, h + 20, "Tipo 1 (×2)")
    c, x = cadeia(ax, 88, y, ["Conv2d", "BatchNorm2d", "ReLU"])
    seta(ax, [(62, y + 39), (88, y + 39)])
    grupo(ax, 204, y - 10, 210, h + 20, "Tipo 2 (×5)")
    c2, x2 = cadeia(ax, 214, y, ["Conv2d", "BatchNorm2d", "ReLU", "Conv2d", "BatchNorm2d"], verdes=True)
    seta(ax, [(x, y + 39), (214, y + 39)])
    camada(ax, 384, y - 2, "Saída (+)", True, w=22, h=82)
    seta(ax, [(x2, y + 39), (384, y + 39)])
    seta(ax, [(198, y + 39), (198, 12), (395, 12), (395, y - 2)], pontilhada=True)
    grupo(ax, 436, y - 10, 244, h + 20, "Tipo 3 (×4)")
    c3, x3 = cadeia(ax, 446, y, ["Conv2d", "BatchNorm2d", "ReLU", "Conv2d", "BatchNorm2d", "AvgPool 3×3/2"])
    seta(ax, [(406, y + 39), (446, y + 39)])
    camada(ax, 650, y - 2, "Saída (+)", True, w=22, h=82)
    seta(ax, [(x3, y + 39), (650, y + 39)])
    caixa(ax, 500, y + h + 18, 110, 22, "Conv2d 1×1/2 · BN", size=7.2)
    seta(ax, [(430, y + 39), (430, y + h + 29), (500, y + h + 29)], pontilhada=True)
    seta(ax, [(610, y + h + 29), (661, y + h + 29), (661, y + 80)], pontilhada=True)
    grupo(ax, 700, y - 10, 138, h + 20, "Tipo 4")
    c4, x4 = cadeia(ax, 710, y, ["Conv2d", "BatchNorm2d", "ReLU", "AvgPool global"])
    seta(ax, [(672, y + 39), (710, y + 39)])
    camada(ax, 856, y, "Linear")
    seta(ax, [(x4, y + 39), (856, y + 39)])
    termo(ax, 892, y + 21, 44, 36, "Logit", size=7.8)
    seta(ax, [(877, y + 39), (892, y + 39)])
    texto(ax, 245, y + h + 46, "sem redução de resolução", size=7.4)
    texto(ax, 555, y + h + 54, "resolução ÷ 2 por bloco", size=7.4)
    salvar(fig, "diag_srnet")


def diag_fase30():
    fig, ax = tela(960, 400)
    termo(ax, 4, 150, 72, 38, "Imagem\nCover")
    grupo(ax, 104, 20, 316, 100, "Custo HILL (fixo)")
    c, x = cadeia(ax, 116, 32, ["Passa-alta", "|·|", "Média 3×3", "1 / (·)", "Média 15×15"], h=76, gap=16)
    seta(ax, [(76, 160), (90, 160), (90, 70), (116, 70)])
    caixa(ax, 444, 52, 92, 36, "logit(2·p_HILL)", size=7.6)
    seta(ax, [(x, 70), (444, 70)])
    texto(ax, 432, 98, "p_HILL", size=7.0)
    grupo(ax, 104, 214, 316, 100, "Rede de correção")
    c2, x2 = cadeia(ax, 116, 226, ["Conv2d", "BatchNorm2d", "LeakyReLU"], h=76)
    seta(ax, [(76, 178), (90, 178), (90, 264), (116, 264)])
    caixa(ax, x2 + 14, 236, 92, 56, "Blocos\nResiduais ×6", VERDE, size=7.8)
    seta(ax, [(x2, 264), (x2 + 14, 264)])
    camada(ax, x2 + 128, 226, "Conv2d", h=76)
    seta(ax, [(x2 + 106, 264), (x2 + 128, 264)])
    soma(ax, 570, 166)
    seta(ax, [(536, 70), (570, 70), (570, 155)])
    seta(ax, [(x2 + 149, 264), (570, 264), (570, 177)])
    texto(ax, 520, 254, "correção z\n(≈ 0 no início)", size=7.2)
    camada(ax, 600, 127, "½ · sigmoide", h=78)
    seta(ax, [(581, 166), (600, 166)])
    termo(ax, 646, 148, 72, 38, "Mapa p")
    seta(ax, [(621, 166), (646, 166)])
    texto(ax, 682, 120, "capacidade:\nH(p) = 0,4·N bits", size=7.2)
    grupo(ax, 744, 20, 208, 274, "Treinamento")
    camada(ax, 756, 128, "double-tanh", h=78)
    seta(ax, [(718, 166), (756, 166)])
    caixa(ax, 792, 40, 148, 40, "Esteganalisador\nSRNet · BN · BCE", LILAS, size=7.6)
    caixa(ax, 792, 146, 148, 40, "Crítico WGAN-GP\nSRNet afim", LILAS, size=7.6)
    seta(ax, [(777, 150), (777, 60), (792, 60)])
    seta(ax, [(777, 166), (792, 166)])
    texto(ax, 866, 104, "Imagem stego suave", size=7.2)
    termo(ax, 820, 222, 92, 40, "Previsão / Nota", size=7.8)
    seta(ax, [(940, 60), (946, 60), (946, 242), (912, 242)])
    seta(ax, [(866, 186), (866, 222)])
    grupo(ax, 104, 340, 560, 50, "")
    texto(ax, 112, 332, "Uso (fora do treinamento)", size=8.0, ha="left")
    seta(ax, [(682, 186), (682, 365), (636, 365)])
    caixa(ax, 466, 348, 170, 34, "Custo ρ = ln(2/p − 2)", size=7.8)
    caixa(ax, 306, 348, 130, 34, "STC (código)", AZUL, size=7.8)
    seta(ax, [(466, 365), (436, 365)])
    termo(ax, 166, 346, 110, 38, "Imagem Stego\n(±1)", size=7.8)
    seta(ax, [(306, 365), (276, 365)])
    termo(ax, 4, 346, 120, 38, "Dados secretos", size=7.8)
    seta(ax, [(124, 365), (140, 365), (140, 400 - 6), (371, 394), (371, 382)])
    salvar(fig, "diag_fase30")


if __name__ == "__main__":
    for f in (diag_pipeline, diag_cod_denso, diag_cod_res, diag_critico, diag_srnet, diag_fase30):
        f()
    print("diagramas em", SAIDA)
