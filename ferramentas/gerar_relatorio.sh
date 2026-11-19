#!/bin/bash
# Gera o PDF do relatório a partir do Markdown, em coluna dupla, e diz quantas páginas deu.
#   bash ferramentas/gerar_relatorio.sh                      # relatorio/RELATORIO.md -> relatorio/RELATORIO.pdf
#   bash ferramentas/gerar_relatorio.sh relatorio/OUTRO.md   # outro arquivo, mesmo esquema
# O limite da entrega é 6 páginas. Com o PDF aberto no Preview, ele recarrega sozinho.
set -euo pipefail
cd "$(dirname "$0")/.."
md=${1:-relatorio/RELATORIO.md}
html=${md%.md}.html
pdf=${md%.md}.pdf
python3 ferramentas/md_para_html.py "$md" --colunas 2 > /dev/null
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$pdf" --virtual-time-budget=6000 "$html" 2> /dev/null
paginas=$(pdfinfo "$pdf" 2> /dev/null | awk '/^Pages/ {print $2}')
echo "$pdf: ${paginas:-?} páginas (limite: 6)"
