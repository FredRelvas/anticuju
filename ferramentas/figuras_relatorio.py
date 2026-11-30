"""Figuras do relatório final (relatorio/RELATORIO.md).

    python3 ferramentas/figuras_relatorio.py && python3 ferramentas/svg_para_png.py rel_

Cada figura tem a largura de uma coluna do PDF (87 mm). O SVG tem 440 px, então 1 px sai com ~0,56 pt e o texto de
12,5 px com ~7 pt. O `grafico.py` desenha só linhas em 660 px (largura de página); daqui ele empresta a paleta e as
cores de texto.

De onde vem cada figura (tudo versionado em relatorio/dados/):
- 1 e 2: perfil_estilo/perfil_1311.csv, perfil_1511.csv e perfil_3011.csv, com o b11, o r8 e o r10 (64 partidas por par
  no cuju, determinísticas, seed 5151);
- 3a: perfil_estilo/acerto_prof_rodadas.csv (tirado dos progresso.csv das rodadas da liga);
- 3b: b9_livre/curvas.csv (as avaliações durante os treinos longos, 64 partidas por ponto).
"""
import csv, math, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grafico import FONT, GRID, INK, INK2, OUT, RAMP5, RULE, SURFACE, esc, listar, num

DADOS = pathlib.Path(__file__).resolve().parent.parent / 'relatorio' / 'dados'
W = 440
F_TIT, F_ROT, F_TICK = 15, 12.5, 11.5
FAIXA = '#efeee9'          # fundo de destaque (a coluna do my_team)


def largura(s, f=F_ROT):
    """Largura aproximada de um texto em Helvetica (px)."""
    return sum(0.33 if c in ' ,.:;|il1()' else 0.62 if c.isupper() or c in 'mw→' else 0.55 for c in s) * f


class Fig:
    """Uma tela SVG de W px com área de plot [x0, x1] × [y0, y1] e escalas lineares."""

    def __init__(self, nome, h, titulo, ml=44, mr=10, mt=52, mb=34):
        self.nome, self.h = nome, h
        self.x0, self.x1, self.y0, self.y1 = ml, W - mr, mt, h - mb
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
                  f'font-family="{FONT}">', f'<rect width="{W}" height="{h}" fill="{SURFACE}"/>']
        self.texto(8, 19, titulo, F_TIT, INK, peso=600)

    def texto(self, x, y, s, f=F_ROT, cor=INK2, ancora='start', peso=None, rot=None):
        extra = (f' font-weight="{peso}"' if peso else '') + (f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else '')
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{f}" fill="{cor}" text-anchor="{ancora}"{extra}>'
                      f'{esc(s)}</text>')

    def linha(self, xa, ya, xb, yb, cor=GRID, w=1, tracejado=None, op=1):
        d = f' stroke-dasharray="{tracejado}"' if tracejado else ''
        self.p.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="{cor}" '
                      f'stroke-width="{w}"{d} opacity="{op}"/>')

    def caminho(self, pts, cor, w=2, op=1):
        d = 'M' + ' L'.join(f'{self.sx(x):.1f},{self.sy(y):.1f}' for x, y in pts)
        self.p.append(f'<path d="{d}" fill="none" stroke="{cor}" stroke-width="{w}" stroke-linejoin="round" '
                      f'stroke-linecap="round" opacity="{op}"/>')

    def ponto(self, x, y, cor, r=4.5, vazado=False):
        """Marcador com anel da cor do fundo (separa pontos sobrepostos); vazado = contorno só."""
        if vazado:
            self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 0.5}" fill="{SURFACE}" stroke="{cor}" stroke-width="2"/>')
        else:
            self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{cor}" stroke="{SURFACE}" stroke-width="1.5"/>')

    def legenda(self, itens, y=36):
        """itens: (rótulo, cor, 'ponto' | 'linha'), numa linha a partir da borda esquerda do plot."""
        x = 8
        for rot, cor, tipo in itens:
            if tipo == 'ponto':
                self.ponto(x + 5, y - 4, cor, r=4.5)
                x += 14
            else:
                self.p.append(f'<rect x="{x}" y="{y - 5.5}" width="16" height="3" rx="1.5" fill="{cor}"/>')
                x += 21
            self.texto(x, y, rot, F_ROT)
            x += largura(rot) + 16

    def eixo_y(self, dom, ticks, fmt, rotulo):
        lo, hi = dom
        self.sy = lambda v: self.y1 - (min(max(v, lo), hi) - lo) / (hi - lo) * (self.y1 - self.y0)
        for v in ticks:
            y = self.sy(v)
            self.linha(self.x0, y, self.x1, y)
            self.texto(self.x0 - 7, y + 4, fmt(v), F_TICK, ancora='end')
        ym = (self.y0 + self.y1) / 2
        self.texto(12, ym, rotulo, F_TICK, ancora='middle', rot=-90)

    def eixo_x(self, dom, ticks, fmt, rotulo):
        lo, hi = dom
        self.sx = lambda v: self.x0 + (v - lo) / (hi - lo) * (self.x1 - self.x0)
        for v in ticks:
            x = self.sx(v)
            self.linha(x, self.y1, x, self.y1 + 4, RULE)
            self.texto(x, self.y1 + 17, fmt(v), F_TICK, ancora='middle')
        self.linha(self.x0, self.y1, self.x1, self.y1, RULE)
        self.texto(self.x1, self.h - 4, rotulo, F_TICK, ancora='end')

    def referencia(self, v, rotulo, x_fim=None):
        y = self.sy(v)
        self.linha(self.x0, y, x_fim or self.x1, y, RULE, 1.3, '5 4')
        if rotulo:
            self.texto(self.x0 + 5, y - 5, rotulo, F_TICK)

    def rotulos_empilhados(self, itens, xt, ancora='start', gap=14, lider=True, desloc=0):
        """itens: (x_px, y_px, texto, destaque). Os textos ficam numa coluna em xt, na ordem vertical dos pontos
        (deslocada `desloc` px), afastados por `gap` px, com um fio de cada texto até o seu ponto."""
        itens = sorted(itens, key=lambda i: i[1])
        ys = [i[1] + desloc for i in itens]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        excesso = ys[-1] - min(ys[-1], self.y1 - 2)       # empurrado para fora do plot: sobe o bloco
        ys = [y - excesso for y in ys]
        for (x, y, s, destaque), yt in zip(itens, ys):
            if lider:
                xl = xt - 3 if ancora == 'start' else xt + 3
                self.linha(x + (5 if xl > x else -5), y, xl, yt, RULE, 0.8)
            self.texto(xt, yt + 4, s, F_ROT, INK if destaque else INK2, ancora, 600 if destaque else None)

    def salvar(self):
        self.p.append('</svg>')
        (pathlib.Path(OUT) / self.nome).write_text('\n'.join(self.p), encoding='utf-8')


def perfil(arquivo):
    """{time: {adversario: linha}} do perfil de estilo."""
    out = {}
    for r in csv.DictReader(open(DADOS / 'perfil_estilo' / arquivo, encoding='utf-8')):
        out.setdefault(r['time'], {})[r['adversario']] = r
    return out


def media_movel(pts, jan):
    out = []
    for i in range(len(pts)):
        a, b = max(0, i - jan // 2), min(len(pts), i + jan // 2 + 1)
        out.append((pts[i][0], sum(v for _x, v in pts[a:b]) / (b - a)))
    return out


# --------------------------------------------------------------------------------------------------------------
# Figura 1: o saldo de cada campeão contra três adversários fixos, em ordem de data

TIMES = [('v2_s1', 'v2'), ('1para4_s3', '1→4'), ('liga_s1', 'liga'), ('dest_passe', 'aluno'), ('kl_fixo_s2', 'KL'),
         ('geracao2', 'ger. 2'), ('M1', 'r1'), ('M2', 'r2'), ('r3_semKL', 'r3'), ('r4', 'r4'), ('b11', 'b11'), ('r8', 'r8'),
         ('r10', 'r10')]
ADVERSARIOS = [('template', 'template', RAMP5[0]), ('omega', 'Omega', RAMP5[1]),
               ('PassingMain_v2', 'PassingMain_v2', RAMP5[2])]


def figura_saldo():
    d = {**perfil('perfil_1311.csv'), **perfil('perfil_3011.csv')}
    f = Fig('rel_fig1_saldo.svg', 300, 'Saldo por partida contra três adversários fixos', mb=50)
    f.legenda([(rot, cor, 'ponto') for _a, rot, cor in ADVERSARIOS])
    f.eixo_y((-7, 15), [-6, -3, 0, 3, 6, 9, 12, 15], lambda v: f'{v:+g}'.replace('+0', '0'), 'saldo por partida')
    n = len(TIMES)
    cw = (f.x1 - f.x0) / n
    cx = lambda i: f.x0 + cw * (i + 0.5)
    # a coluna do my_team, atrás de tudo (entra logo depois do fundo)
    i4 = n - 1
    f.p.insert(2, f'<rect x="{cx(i4) - cw / 2:.1f}" y="{f.y0 - 4}" width="{cw:.1f}" height="{f.y1 - f.y0 + 4}" fill="{FAIXA}"/>')
    f.texto(f.x1 - 3, f.y1 - 8, 'my_team', 10, INK2, 'end')     # embaixo: em cima fica o ponto contra o template
    f.referencia(0, '')
    for i, (t, rot) in enumerate(TIMES):
        f.texto(cx(i), f.y1 + 16, rot, 10, INK2, 'middle')
        for k, (adv, _r, cor) in enumerate(ADVERSARIOS):
            r = d[t][adv]
            s, ep = float(r['saldo']), float(r['saldo_ep'])
            x = cx(i) + (k - 1) * 9
            f.linha(x, f.sy(s - 1.96 * ep), x, f.sy(s + 1.96 * ep), cor, 1.5, op=0.8)
            f.ponto(x, f.sy(s), cor, 4, vazado=(t == 'r3_semKL'))
    f.linha(f.x0, f.y1, f.x1, f.y1, RULE)
    # as duas linhagens, com uma chave embaixo dos nomes
    for a, b, rot in ((0, 2, 'imitar o template'), (3, n - 1, 'destilar o PassingMain_v2')):
        xa, xb, y = cx(a) - cw * 0.42, cx(b) + cw * 0.42, f.y1 + 25
        f.linha(xa, y, xb, y, RULE, 1)
        f.linha(xa, y, xa, y - 4, RULE, 1)
        f.linha(xb, y, xb, y - 4, RULE, 1)
        f.texto((xa + xb) / 2, y + 13, rot, F_TICK, INK2, 'middle')
    f.salvar()


# --------------------------------------------------------------------------------------------------------------
# Figura 2: estilo (distância entre companheiros) contra o saldo diante do Omega

FAMILIAS = {'imitar + PPO': RAMP5[0], 'destilar + KL': RAMP5[1], 'sem KL': RAMP5[2]}
PONTOS = [  # (time, arquivo, rótulo, família)
    ('v2_s1', 'perfil_1311.csv', 'v2, 1 jogador', 'imitar + PPO'),
    ('1para4_s3', 'perfil_1311.csv', '1→4', 'imitar + PPO'),
    ('liga_s1', 'perfil_1311.csv', 'liga', 'imitar + PPO'),
    ('dest_passe', 'perfil_1311.csv', 'aluno', 'destilar + KL'),
    ('kl_fixo_s2', 'perfil_1311.csv', 'KL 0,2', 'destilar + KL'),
    ('geracao2', 'perfil_1311.csv', 'ger. 2', 'destilar + KL'),
    ('M1', 'perfil_1311.csv', 'r1', 'destilar + KL'),
    ('M2', 'perfil_1311.csv', 'r2', 'destilar + KL'),
    ('r4', 'perfil_1311.csv', 'r4', 'destilar + KL'),
    ('r10', 'perfil_3011.csv', 'r10, my_team', 'destilar + KL'),
    ('r3_semKL', 'perfil_1311.csv', 'r3', 'sem KL'),
    ('b9_livre', 'perfil_1511.csv', '2,5B com template', 'sem KL'),
    ('b9_livre_organizado', 'perfil_1511.csv', '2,5B sem template', 'sem KL'),
]


def figura_estilo():
    perfis = {a: perfil(a) for a in ('perfil_1311.csv', 'perfil_1511.csv', 'perfil_3011.csv')}
    f = Fig('rel_fig2_estilo.svg', 248, 'Espaçamento do time e saldo contra o Omega', mb=36)
    f.legenda([(rot, cor, 'ponto') for rot, cor in FAMILIAS.items()])
    f.eixo_y((-6.6, 4.4), [-6, -4, -2, 0, 2, 4], lambda v: f'{v:+g}'.replace('+0', '0'), 'saldo por partida × Omega')
    f.eixo_x((4, 36), [5, 10, 15, 20, 25, 30, 35], lambda v: f'{v:g}', 'distância média entre companheiros, m')
    f.referencia(0, '', x_fim=f.sx(28.5))
    pts = []
    for t, arq, rot, fam in PONTOS:
        linhas = perfis[arq][t]
        dist = sum(float(r['dist_companheiros_m']) for r in linhas.values()) / len(linhas)
        r = linhas['omega']
        s, ep = float(r['saldo']), float(r['saldo_ep'])
        x, y = f.sx(dist), f.sy(s)
        f.linha(x, f.sy(s - 1.96 * ep), x, f.sy(s + 1.96 * ep), FAMILIAS[fam], 1.2, op=0.55)
        pts.append((x, y, rot, fam, t))
    for x, y, rot, fam, t in pts:
        f.ponto(x, y, FAMILIAS[fam], 5)
    # rótulos: os do 2-2 numa coluna à direita, os sem KL numa coluna à esquerda, os do enxame ao lado do ponto
    dois_dois = [(x, y, rot, t == 'r10') for x, y, rot, fam, t in pts if fam == 'destilar + KL']
    f.rotulos_empilhados(dois_dois, f.sx(29.5), 'start', gap=14)
    sem_kl = [(x, y, rot, False) for x, y, rot, fam, t in pts if fam == 'sem KL']
    f.rotulos_empilhados(sem_kl, f.sx(12.5), 'end', gap=14, desloc=-21)
    for x, y, rot, fam, t in pts:
        if fam == 'imitar + PPO':
            f.texto(x + 9, y + 4, rot, F_ROT, INK2)
    f.salvar()


# --------------------------------------------------------------------------------------------------------------
# Figura 3: a âncora de KL. (a) o estilo durante cada rodada da liga; (b) o saldo contra o my_team nos treinos longos

RODADAS = [('r1', 'r1, KL 0,1'), ('r2', 'r2, KL 0,05'), ('r4', 'r4, KL 0,02'), ('r3', 'r3, KL 0')]


def figura_kl():
    series = {}
    for r in csv.DictReader(open(DADOS / 'perfil_estilo' / 'acerto_prof_rodadas.csv', encoding='utf-8')):
        series.setdefault(r['rodada'], []).append((int(r['passos']), float(r['acerto_prof'])))
    f = Fig('rel_fig3a_kl_estilo.svg', 250, 'Ações iguais às do PassingMain_v2 durante o treino', ml=52, mr=100, mt=34)
    f.eixo_y((0, 0.5), [0, 0.1, 0.2, 0.3, 0.4, 0.5], lambda v: f'{v * 100:.0f}%', 'ações iguais, %')
    f.eixo_x((0, 100e6), [0, 25e6, 50e6, 75e6, 100e6], lambda v: f'{v / 1e6:g}M' if v else '0', 'passos de treino')
    fins = []
    for k, (rod, rot) in enumerate(RODADAS):
        pts = media_movel(series[rod], 15)
        f.caminho(pts, RAMP5[k])
        fins.append((f.sx(pts[-1][0]), f.sy(pts[-1][1]), rot, rod == 'r4'))
    f.rotulos_empilhados(fins, f.x1 + 18, 'start', gap=14, lider=True, desloc=-8)
    f.salvar()

    longos = {}
    for r in csv.DictReader(open(DADOS / 'b9_livre' / 'curvas.csv', encoding='utf-8')):
        longos.setdefault(r['run'], []).append((int(r['passos']), float(r['x_r4'])))
    f = Fig('rel_fig3b_longos.svg', 196, 'Treinos longos sem KL: saldo contra o r4', mr=86, mt=34)
    f.eixo_y((-2.5, 0.5), [-2, -1, 0], lambda v: f'{v:+g}'.replace('+0', '0'), 'saldo por partida × r4')
    f.eixo_x((0, 2.5e9), [0, 0.5e9, 1e9, 1.5e9, 2e9, 2.5e9], lambda v: num(v / 1e9) + 'B' if v else '0',
             'passos de treino a partir do r4')
    f.referencia(0, 'empate com o r4')
    fins = []
    for k, (run, rot) in enumerate((('b9_livre', 'com template'), ('b9_livre_organizado', 'sem template'))):
        pts = longos[run]
        for x, v in pts:
            f.p.append(f'<circle cx="{f.sx(x):.1f}" cy="{f.sy(v):.1f}" r="1.8" fill="{RAMP5[k]}" opacity="0.35"/>')
        m = media_movel(pts, 7)
        f.caminho(m, RAMP5[k])
        fins.append((f.sx(m[-1][0]), f.sy(m[-1][1]), rot, False))
    f.rotulos_empilhados(fins, f.x1 + 6, 'start', gap=14, lider=False)
    f.salvar()


if __name__ == '__main__':
    figura_saldo()
    figura_estilo()
    figura_kl()
    listar()
