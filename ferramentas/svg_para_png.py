"""Converte os SVGs de figuras/ em PNG e descarta os SVGs (macOS).

    python ferramentas/svg_para_png.py            # todos os SVGs de figuras/
    python ferramentas/svg_para_png.py ppo_p4     # so os que comecam com isso

Usa o `qlmanage` do macOS, que renderiza o SVG numa miniatura de canvas
quadrado; o corte devolve a proporcao do original (lida do width/height de
cada SVG: 660x390 nas figuras do grafico.py, 440 de largura nas do
figuras_relatorio.py). Nao ha cairosvg nem inkscape nesta maquina, e o Chrome
headless so exporta PDF. Os SVGs precisam ser mais largos que altos.
"""
import glob, os, pathlib, re, shutil, subprocess, sys, tempfile
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / 'relatorio' / 'figuras'

prefixo = sys.argv[1] if len(sys.argv) > 1 else ''
svgs = sorted(glob.glob(str(FIG / f'{prefixo}*.svg')))
if not svgs:
    sys.exit(f'nenhum SVG em figuras/ com prefixo {prefixo!r}')

tmp = tempfile.mkdtemp()
subprocess.run(['qlmanage', '-t', '-s', '1980', '-o', tmp] + svgs,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def proporcao(svg):
    """altura / largura do SVG, do cabecalho <svg width=... height=...>."""
    cab = open(svg, encoding='utf-8').read(400)
    w, h = (float(re.search(rf'{k}="([0-9.]+)"', cab).group(1)) for k in ('width', 'height'))
    return h / w


n = 0
for f in sorted(glob.glob(tmp + '/*.svg.png')):
    im = Image.open(f)
    w, _ = im.size
    nome = os.path.basename(f)[:-len('.png')]
    destino = FIG / nome.replace('.svg', '.png')
    im.crop((0, 0, w, round(w * proporcao(FIG / nome)))).save(destino)
    n += 1
shutil.rmtree(tmp)

for s in svgs:
    os.remove(s)
print(f'{n} PNGs em figuras/ ({len(svgs)} SVGs removidos)')
