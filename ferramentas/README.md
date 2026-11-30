# Ferramentas de relatório

Gráficos e PDF sem matplotlib, pandoc nem LaTeX. Rodam com o `python3` do sistema (precisa de
Pillow para o PNG) e com o Google Chrome em modo headless para o PDF. O caminho foi construído
contornando o que não instala nesta máquina.

As figuras saem **direto dos CSVs que cada run grava** (`runs/<run>/progresso.csv` e
`avaliacao.csv`, mais os `resumo.json`). Não dependem do W&B. Para os resultados das 4090, traga
os CSVs com `rsync` (ver `baterias/README.md`) e aponte o script de figuras para eles.

| Arquivo | Papel |
|---|---|
| `grafico.py` | motor de gráficos em SVG puro; grava em `relatorio/figuras/` |
| `figuras_preparacao.py` | as figuras do `relatorio/RELATORIO_PREPARACAO.md`. **Modelo para figuras novas:** copie e troque as séries |
| `figuras_relatorio.py` | as figuras do `relatorio/RELATORIO.md`, na largura de uma coluna do PDF (440 px ≈ 87 mm): pontos com IC, dispersão com rótulos e linhas. Tem a própria tela SVG (`Fig`), porque o `grafico.py` só desenha linhas em 660 px |
| `svg_para_png.py` | SVG → PNG via `qlmanage` (macOS), e apaga os SVGs; o corte segue o tamanho de cada SVG |
| `md_para_html.py` | Markdown → HTML com o CSS de impressão A4 (para virar PDF no Chrome) |

## 1. Gerar os gráficos

```bash
python3 ferramentas/figuras_preparacao.py          # SVGs em relatorio/figuras/
python3 ferramentas/svg_para_png.py prep_          # PNGs (só os de um prefixo), apaga os SVGs
python3 ferramentas/figuras_relatorio.py && python3 ferramentas/svg_para_png.py rel_   # as do relatório final
```

`chart(path, título, subtítulo, chave, séries, rótulo_y, ...)`: cada série é
`(rótulo, cor, {'series': {chave: [(x, y), ...]}}, estilo)`. Recursos do motor:

- `ylog` escala log · `ysym=t` escala **simlog**: linear perto de zero, log além de `t`. Com
  `ysym`, passe `ydom` e `yticks` explícitos.
- `smooth=N` média móvel. Métricas por update são ruidosas demais para o traço cru; diga no
  subtítulo que o alisamento foi aplicado.
- `band=N` faixa de ±1 desvio-padrão móvel · `clip=(p1, p2)` domínio por percentil.
- `ypos` impede o domínio de descer abaixo de zero · `zero` força o zero no domínio ·
  `refline=(v, rótulo)` linha de referência.
- `xmax`, `xlab`, `xfmt` controlam o eixo x (ex.: passos em milhões, `lambda s: f'{s/1e6:g}M'`).
- 4º item da série: `False` cheia, `True` tracejada, ou um padrão SVG como `'1.5 3'`. Rótulo vazio
  (`''`) tira a entrada da legenda.

**Convenções:** paleta **categórica** (azul, laranja, verde-água, amarelo, magenta: matizes
distintos, validados para daltonismo), rótulo direto na ponta de cada linha. Seeds do mesmo
config usam o mesmo matiz, com a linha cheia para a seed 1 e tracejada para a seed 2.
**Sempre abra a figura e olhe antes de dar por pronta.**

## 2. Markdown → PDF

O relatório final sai com um comando só, em coluna dupla, que também diz quantas páginas deu:

```bash
bash ferramentas/gerar_relatorio.sh        # relatorio/RELATORIO.md -> relatorio/RELATORIO.pdf
```

Por baixo, são os dois passos abaixo. Um parágrafo que começa com `[n] ` sai como referência, em letra menor.

```bash
python3 ferramentas/md_para_html.py relatorio/relatorio.md
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=relatorio/relatorio.pdf --virtual-time-budget=6000 relatorio/relatorio.html
```

O `md_para_html.py` cobre o subconjunto de Markdown dos relatórios: títulos (`#` a `###`),
parágrafos, `código`, **negrito**, *itálico*, links, linhas de figuras e **tabelas de pipe**.
Também aplica o CSS de impressão A4. Uma linha com 1 a 4 figuras vira `.cols1`…`.cols4`. Em tabelas,
células curtas com número não quebram. As tabelas saem no estilo booktabs dos artigos em LaTeX, com filetes só em cima,
sob o cabeçalho e embaixo, e cada coluna alinhada pelo separador do Markdown (`---:` à direita, `:---:` no centro). A
legenda é o parágrafo logo depois da tabela ou da figura que começa com `Tabela n: ` ou `Figura n: `, e sai embaixo dela,
na mesma coluna. Em coluna dupla, uma tabela larga com legenda sai das colunas e fecha a página, com quebra depois
dela. O texto de antes se divide igual entre as duas colunas, acima da tabela. Dentro das colunas, o Chrome ignora a
quebra de página depois de um `column-span`.

Confira a contagem de páginas antes de entregar:

```bash
python3 -c "import re;d=open('relatorio/relatorio.pdf','rb').read();print(len(re.findall(rb'/Type\s*/Page[^s]',d)))"
```
