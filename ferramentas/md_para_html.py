import re, sys, html
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent   # raiz do repo

# uso: python3 ferramentas/md_para_html.py relatorio/RELATORIO.md [--colunas 2]
# Com --colunas 2, tudo depois do primeiro '## ' vai em coluna dupla (o título e o resumo ficam na largura toda), e
# as tabelas com 6 colunas ou mais e as linhas com 2+ figuras ocupam a largura toda; uma figura sozinha fica na coluna.
# Um parágrafo que começa com '[n] ' é uma referência bibliográfica: sai em letra menor, alinhado à esquerda.
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
SRC = ARGS[0] if ARGS else 'relatorio.md'
COLUNAS = int(sys.argv[sys.argv.index('--colunas') + 1]) if '--colunas' in sys.argv else 1
ARGS = [a for a in ARGS if a != str(COLUNAS)] if COLUNAS > 1 else ARGS
md = open(ROOT/SRC, encoding="utf-8").read()
# comentários HTML não vão para o PDF: guardam no .md de onde vem cada dado, sem pesar no texto
md = re.sub(r'[ \t]*<!--.*?-->', '', md, flags=re.S)
# um titulo colado no paragrafo anterior sairia como '## ...' literal;
# garante a linha em branco antes de qualquer '#' em inicio de linha
md = re.sub(r'(?m)([^\n])\n(#{1,6} )', r'\1\n\n\2', md)
blocks = [b for b in re.split(r'\n\s*\n', md) if b.strip()]

def inline(t):
    t = html.escape(t)
    t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t)
    t = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', t)
    t = re.sub(r'(https?://[^\s<]+)', r'<a href="\1">\1</a>', t)
    return t

LISTA = re.compile(r'^(- |\d+\. )')

def lista(b):
    """Um bloco com itens de lista ('- ' ou '1. '), talvez depois de uma frase de abertura; as linhas recuadas
    continuam o item de cima."""
    antes, itens = [], []
    for l in b.split(chr(10)):
        if LISTA.match(l):
            itens.append([LISTA.sub('', l, count=1)])
        elif itens and l.startswith(' '):
            itens[-1].append(l.strip())
        elif itens:
            itens[-1].append(l.strip())
        else:
            antes.append(l.strip())
    tag = 'ol' if re.match(r'^\d+\. ', next(l for l in b.split(chr(10)) if LISTA.match(l))) else 'ul'
    html_ = f'<p>{inline(" ".join(antes))}</p>' if antes else ''
    return html_ + f'<{tag}>' + ''.join(f'<li>{inline(" ".join(i))}</li>' for i in itens) + f'</{tag}>'

out = []
for b in blocks:
    b = b.strip()
    if b.startswith('> '):
        out.append(f'<p class="nota">{inline(" ".join(l.lstrip("> ").strip() for l in b.split(chr(10))))}</p>')
    elif any(LISTA.match(l) for l in b.split(chr(10))) and not b.startswith('|') and not b.startswith('#'):
        out.append(lista(b))
    elif b.startswith('# '):
        out.append(f'<h1>{inline(b[2:])}</h1>')
    elif b.startswith('### '):
        out.append(f'<h3>{inline(b[4:])}</h3>')
    elif b.startswith('## '):
        out.append(f'<h2>{inline(b[3:])}</h2>')
    elif b.startswith('|'):
        linhas = [l.strip() for l in b.split(chr(10)) if l.strip().startswith('|')]
        celulas = [[c.strip() for c in l.strip('|').split('|')] for l in linhas]
        # a segunda linha e o separador (|---|---|), nao e conteudo
        corpo = [c for c in celulas[1:] if not all(set(x) <= set('-: ') for x in c)]
        cab = ''.join(f'<th>{inline(c)}</th>' for c in celulas[0])
        def cel(c):
            nw = ' class="nw"' if len(c) <= 18 and any(d.isdigit() for d in c) else ''
            return f'<td{nw}>{inline(c)}</td>'
        tr = ''.join('<tr>' + ''.join(cel(c) for c in linha) + '</tr>' for linha in corpo)
        larga = ' class="larga"' if len(celulas[0]) >= 6 else ''
        out.append(f'<table{larga}><thead><tr>{cab}</tr></thead><tbody>{tr}</tbody></table>')
    elif b.startswith('!['):
        imgs = re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', b)
        n = len(imgs)
        cells = ''.join(f'<figure><img src="{s}" alt="{html.escape(a)}"></figure>' for a, s in imgs)
        out.append(f'<div class="figs cols{n}">{cells}</div>')
    else:
        ref = ' class="ref"' if re.match(r'^\[\d+\] ', b) else ''
        out.append(f'<p{ref}>{inline(" ".join(l.strip() for l in b.split(chr(10))))}</p>')

CSS = """
@page { size: A4; margin: 14mm 15mm 12mm 15mm; }
* { box-sizing: border-box; }
body { margin:0; font: 10pt/1.38 Helvetica, Arial, sans-serif; color:#111; }
h1 { font-size: 16pt; margin: 0 0 6pt; letter-spacing:-.2pt; }
h3 { font-size: 10pt; margin: 7pt 0 3pt; break-after: avoid; }
h2 { font-size: 11.5pt; margin: 10pt 0 4pt; padding-top: 5pt;
     border-top: 1px solid #d8d7d3; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; hyphens: auto; }
p.ref { font-size: 8.2pt; line-height: 1.3; margin: 0 0 2.5pt; text-align: left; }
code { font: 9.3pt/1 "SF Mono", Menlo, Consolas, monospace; background:#f2f1ee;
       padding: .5pt 2.5pt; border-radius: 2px; }
a { color:#1c5cab; text-decoration: none; word-break: break-all; }
.figs { display:flex; flex-wrap:wrap; gap:3mm; margin: 5pt 0 6pt;
        break-inside: avoid; align-items:flex-start; justify-content:center; }
/* Todas as figuras ocupam meia largura: 2 por linha, e a sobra desce para a
   linha seguinte no mesmo tamanho (3 viram 2+1, 4 viram 2+2). O flex-grow: 0
   e o que impede a figura orfa de esticar ate a largura toda. */
.figs figure { margin:0; flex:0 1 calc(50% - 1.5mm); min-width:0; }
.figs.cols1 figure { flex-basis: 72%; }
/* numa linha de 3 figuras (2+1), a que desce sozinha pode ser maior: ela tem a
   largura toda disponivel e e sempre a figura-resumo do grupo. */
.figs.cols3 figure:last-child { flex-basis: 62%; }
.figs img { width:100%; height:auto; display:block; }
strong { font-weight:650; }
table { border-collapse: collapse; width:100%; font-size: 8.8pt; margin: 4pt 0 7pt;
        break-inside: avoid; }
th { text-align:left; font-weight:650; border-bottom: 1px solid #b9b8b4; padding: 2.2pt 4pt; }
td { border-bottom: 1px solid #e8e7e4; padding: 2.2pt 4pt; vertical-align: top; }
td code, th code { font-size: 8.2pt; }
/* celulas curtas com numero nao quebram: sem isso um valor como 2,5e-4 vira
   duas linhas. Marcado por conteudo (ver `cel` acima), e nao por posicao: uma
   coluna de texto longo na mesma posicao estouraria a largura da pagina. */
td.nw { white-space: nowrap; }
ul, ol { margin: 0 0 6pt; padding-left: 13pt; }
li { margin: 0 0 2pt; text-align: justify; hyphens: auto; }
p.nota { font-size: 8.8pt; color:#555; border-left: 2px solid #d8d7d3; padding-left: 6pt; }
.duas { column-count: 2; column-gap: 6mm; }
.duas table { font-size: 7.6pt; }
.duas th, .duas td { padding: 1.6pt 2.6pt; }
.duas table.larga, .duas .figs:not(.cols1) { column-span: all; }
/* em coluna dupla, uma figura sozinha fica na coluna, na largura dela (as do figuras_relatorio.py tem 87 mm) */
.duas .figs.cols1 figure { flex-basis: 100%; }
.duas h2 { break-after: avoid; }
"""
titulo = next((b[2:].strip() for b in blocks if b.startswith('# ')), SRC)
if COLUNAS > 1:                       # o título e o resumo na largura toda; o resto em colunas
    i = next((k for k, o in enumerate(out) if o.startswith('<h2>')), len(out))
    out = out[:i] + ['<div class="duas">'] + out[i:] + ['</div>']
doc = ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
       f'<title>{html.escape(titulo)}</title><style>{CSS}</style></head><body>'
       + '\n'.join(out) + '</body></html>')
open(ROOT/SRC.replace('.md', '.html'), 'w', encoding="utf-8").write(doc)
print(f'{len(blocks)} blocos -> {SRC.replace(chr(46)+chr(109)+chr(100), chr(46)+"html")}')
