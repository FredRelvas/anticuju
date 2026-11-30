import re, sys, html
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent   # raiz do repo

# uso: python3 ferramentas/md_para_html.py relatorio/RELATORIO.md [--colunas 2]
# Com --colunas 2, tudo depois do primeiro '## ' vai em coluna dupla (o título e o resumo ficam na largura toda), e
# as tabelas com 6 colunas ou mais e as linhas com 2+ figuras ocupam a largura toda; uma figura sozinha fica na coluna.
# Um parágrafo que começa com '[n] ' é uma referência bibliográfica: sai em letra menor, alinhado à esquerda.
# As tabelas seguem o estilo booktabs dos artigos em LaTeX: filete grosso em cima e embaixo, fino sob o cabeçalho, nenhum
# entre as linhas, e cada coluna alinhada pelo separador do Markdown (---: à direita, :---: no centro). Um parágrafo que
# começa com 'Tabela n: ' ou 'Figura n: ' logo depois de uma tabela ou figura é a legenda dela: sai embaixo, em letra
# menor, e as duas ficam juntas na mesma coluna.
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
LEGENDA = re.compile(r'^(Tabela|Figura) \d+: ')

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
        # a segunda linha e o separador (|---|---:|:---:|): nao e conteudo, mas diz o alinhamento de cada coluna
        sep = next((c for c in celulas[1:] if all(set(x) <= set('-: ') for x in c)), [])
        corpo = [c for c in celulas[1:] if c is not sep]
        alin = ['c' if x.startswith(':') and x.endswith(':') else 'd' if x.endswith(':') else '' for x in sep]
        alin += [''] * len(celulas[0])
        def classe(*nomes):
            nomes = [n for n in nomes if n]
            return f' class="{" ".join(nomes)}"' if nomes else ''
        # cabeçalho curto numa linha só, como nos artigos; o longo quebra
        cab = ''.join(f'<th{classe(alin[i], "nw" if len(c) <= 12 else "")}>{inline(c)}</th>'
                      for i, c in enumerate(celulas[0]))
        def cel(i, c):
            nw = 'nw' if len(c) <= 18 and any(d.isdigit() for d in c) else ''
            return f'<td{classe(nw, alin[i])}>{inline(c)}</td>'
        tr = ''.join('<tr>' + ''.join(cel(i, c) for i, c in enumerate(linha)) + '</tr>' for linha in corpo)
        larga = ' class="larga"' if len(celulas[0]) >= 6 else ''
        out.append(f'<table{larga}><thead><tr>{cab}</tr></thead><tbody>{tr}</tbody></table>')
    elif b.startswith('!['):
        imgs = re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', b)
        n = len(imgs)
        cells = ''.join(f'<figure><img src="{s}" alt="{html.escape(a)}"></figure>' for a, s in imgs)
        out.append(f'<div class="figs cols{n}">{cells}</div>')
    else:
        ref = ' class="ref"' if re.match(r'^\[\d+\] ', b) else ' class="legenda"' if LEGENDA.match(b) else ''
        out.append(f'<p{ref}>{inline(" ".join(l.strip() for l in b.split(chr(10))))}</p>')

# a legenda vai embaixo da tabela ou da figura e fica na mesma coluna que ela; se a tabela ou a linha de figuras ocupa
# a largura toda, a legenda também
agrupado = []
for o in out:
    if o.startswith('<p class="legenda">') and agrupado and agrupado[-1].startswith(('<table', '<div class="figs')):
        anterior = agrupado.pop()
        abre = anterior.split('>', 1)[0]
        larga = ' larga' if 'larga' in abre or ('figs' in abre and 'cols1' not in abre) else ''
        agrupado.append(f'<div class="bloco{larga}">{anterior}{o}</div>')
    else:
        agrupado.append(o)
out = agrupado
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
/* tabelas no estilo booktabs: filete grosso em cima e embaixo, fino sob o cabeçalho, nenhum entre as linhas; a tabela
   tem a largura do conteúdo, centrada, como nos artigos em LaTeX */
table { border-collapse: collapse; font-size: 8.8pt; margin: 4pt auto 7pt; break-inside: avoid;
        border-top: 1.1pt solid #111; border-bottom: 1.1pt solid #111; }
th { text-align:left; font-weight:650; border-bottom: .6pt solid #111; padding: 2.6pt 4pt 2.2pt;
     vertical-align: bottom; }
td { padding: 1.3pt 4pt; vertical-align: top; }
tbody tr:first-child td { padding-top: 2.8pt; }
tbody tr:last-child td { padding-bottom: 2.6pt; }
th.d, td.d { text-align: right; }
th.c, td.c { text-align: center; }
/* a tabela ou figura com a legenda embaixo, juntas na mesma coluna */
.bloco { break-inside: avoid; margin: 5pt 0 10pt; }
.bloco table, .bloco .figs { margin-bottom: 0; }
p.legenda { font-size: 8.6pt; line-height: 1.32; margin: 4pt 0 0; }
td code, th code { font-size: 8.2pt; }
/* celulas curtas com numero nao quebram: sem isso um valor como 2,5e-4 vira
   duas linhas. Marcado por conteudo (ver `cel` acima), e nao por posicao: uma
   coluna de texto longo na mesma posicao estouraria a largura da pagina. */
td.nw, th.nw { white-space: nowrap; }
ul, ol { margin: 0 0 6pt; padding-left: 13pt; }
li { margin: 0 0 2pt; text-align: justify; hyphens: auto; }
p.nota { font-size: 8.8pt; color:#555; border-left: 2px solid #d8d7d3; padding-left: 6pt; }
.duas { column-count: 2; column-gap: 6mm; }
.duas table { font-size: 7.6pt; }
.duas th { padding: 2.2pt 2.6pt 1.8pt; }
.duas td { padding: 1.1pt 2.6pt; }
.duas table.larga, .duas .figs:not(.cols1), .duas .bloco.larga { column-span: all; }
.duas .bloco table.larga, .duas .bloco .figs { column-span: none; }
/* tabela com legenda na largura toda: fora das colunas, e fecha a página (ver o fim do script) */
.fora { break-after: page; }
.fora table { font-size: 7.6pt; }
.fora th { padding: 2.2pt 2.6pt 1.8pt; }
.fora td { padding: 1.1pt 2.6pt; }
/* em coluna dupla, uma figura sozinha fica na coluna, na largura dela (as do figuras_relatorio.py tem 87 mm) */
.duas .figs.cols1 figure { flex-basis: 100%; }
.duas h2 { break-after: avoid; }
"""
titulo = next((b[2:].strip() for b in blocks if b.startswith('# ')), SRC)
if COLUNAS > 1:                       # o título e o resumo na largura toda; o resto em colunas
    i = next((k for k, o in enumerate(out) if o.startswith('<h2>')), len(out))
    # Uma tabela ou figura com legenda na largura toda fecha a página. Com texto embaixo dela, o leitor não sabe se
    # continua na outra coluna ou se pula a tabela (Fred, 24/11). Ela sai das colunas, e o texto de antes se divide
    # igual entre as duas, acima dela. No .md, ela vai logo depois do parágrafo que enche a página, e duas seguidas
    # fecham a página juntas. Dentro das colunas, o Chrome ignora a quebra de página depois de um column-span.
    novo, k = ['<div class="duas">'], i
    while k < len(out):
        if out[k].startswith('<div class="bloco larga">'):
            grupo = []
            while k < len(out) and out[k].startswith('<div class="bloco larga">'):
                grupo.append(out[k]); k += 1
            novo += ['</div>', '<div class="fora">'] + grupo + ['</div>', '<div class="duas">']
        else:
            novo.append(out[k]); k += 1
    out = out[:i] + novo + ['</div>']
doc = ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
       f'<title>{html.escape(titulo)}</title><style>{CSS}</style></head><body>'
       + '\n'.join(out) + '</body></html>')
open(ROOT/SRC.replace('.md', '.html'), 'w', encoding="utf-8").write(doc)
print(f'{len(blocks)} blocos -> {SRC.replace(chr(46)+chr(109)+chr(100), chr(46)+"html")}')
