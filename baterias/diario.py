"""Escreve no experimentos/DIARIO.md: a entrada no fim e a linha dela no índice "Em uma tela".

O índice fica entre os marcadores `<!-- indice -->` e `<!-- /indice -->` no topo do diário. Sem os
marcadores, só a entrada é escrita.
"""
import datetime
import os

CAMINHO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experimentos", "DIARIO.md")
FIM_INDICE = "<!-- /indice -->"


def registra(titulo: str, corpo: str, resumo: str, caminho: str = CAMINHO) -> None:
    """Acrescenta `## <data> — <titulo>` + `corpo` ao fim e `| dd/mm | titulo | resumo |` ao índice."""
    hoje = datetime.date.today()
    texto = open(caminho, encoding="utf-8").read() if os.path.exists(caminho) else ""
    linha = f"| {hoje:%d/%m} | {titulo} | {resumo} |\n"
    if FIM_INDICE in texto:
        texto = texto.replace(FIM_INDICE, linha + FIM_INDICE, 1)
    entrada = f"\n## {hoje.isoformat()} — {titulo}\n\n{corpo.strip()}\n"
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(texto.rstrip("\n") + "\n" + entrada)
