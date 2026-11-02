"""Figuras do relatório de preparação (relatorio/RELATORIO_PREPARACAO.md).

    python3 ferramentas/figuras_preparacao.py && python3 ferramentas/svg_para_png.py prep_

As curvas de A e B vêm de relatorio/dados/preparacao/ (versionadas); as do modelo de mundo, de
runs/mundo_B (só no Mac do Fred; os números estão no DIARIO de 31/10).
"""
import csv, json, math, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from grafico import RAMP2, RAMP3, RAMP5, chart, listar, num

ROOT = pathlib.Path(__file__).resolve().parent.parent
DADOS = ROOT / 'relatorio' / 'dados' / 'preparacao'
RUNS = ROOT / 'runs'
M = lambda s: f'{s / 1e6:g}M'


def rec_csv(caminho, x, y):
    if not os.path.exists(caminho):
        return None
    pts = [(int(float(l[x])), float(l[y])) for l in csv.DictReader(open(caminho, encoding="utf-8")) if l.get(y) not in (None, '', 'nan')]
    return {'series': {y: pts}} if pts else None


def renomeia(rec, de, para):
    return None if rec is None else {'series': {para: rec['series'][de]}}


def figuras_baselines():
    A = DADOS / 'A_ppo_zero_avaliacao.csv'
    B = DADOS / 'B_bc_ppo_avaliacao.csv'
    xmax = 25_000_000
    series = []
    for rot, cor, cam in (('A: PPO do zero', RAMP2[0], A), ('B: BC da IA + PPO', RAMP2[1], B)):
        series.append((rot, cor, renomeia(rec_csv(cam, 'passos', 'det_saldo'), 'det_saldo', 'saldo'), False))
        series.append((rot + ' (estoc.)', cor, renomeia(rec_csv(cam, 'passos', 'est_saldo'), 'est_saldo', 'saldo'), True))
    chart('prep_saldo.svg', 'Saldo de gols contra a IA do jogo (0,05) durante o treino na CPU',
          '32 partidas por ponto, seeds fixas; cheia = argmax, tracejada = amostrando',
          'saldo', series, 'saldo médio por partida', zero=True, xmax=xmax, endlabels=True,
          xlab='passos de ambiente', xfmt=M, refline=(0, 'empate'))
    for chave, titulo in (('det_gols_contra', 'Gols sofridos'),):   # só as figuras que o relatório usa
        s = [('A: PPO do zero', RAMP2[0], renomeia(rec_csv(A, 'passos', chave), chave, 'g'), False),
             ('B: BC da IA + PPO', RAMP2[1], renomeia(rec_csv(B, 'passos', chave), chave, 'g'), False)]
        chart(f'prep_{chave}.svg', f'{titulo} por partida contra a IA (0,05), política determinística',
              '32 partidas completas por ponto, seeds fixas', 'g', s, 'gols por partida', ypos=True, zero=True,
              xmax=xmax, endlabels=True, xlab='passos de ambiente', xfmt=M)


def figuras_mundo():
    for nome in ('mundo_B', 'mundo_A', 'mundo'):
        cam = RUNS / nome / 'resumo.json'
        if cam.exists():
            break
    else:
        return
    r = json.load(open(cam, encoding="utf-8"))
    ma = r['malha_aberta']
    H = len(ma['bola_modelo'])
    serie = lambda k: {'series': {'e': [(h + 1, v) for h, v in enumerate(ma[k])]}}
    s = [('bola: modelo de mundo', RAMP3[0], serie('bola_modelo'), False),
         ('bola: vel. const.', RAMP3[0], serie('bola_vel_const'), True),
         ('jogadores: modelo', RAMP3[1], serie('jog_modelo'), False),
         ('jogadores: vel. const.', RAMP3[1], serie('jog_vel_const'), True)]
    chart('prep_mundo_horizonte.svg', 'Erro acumulado do modelo de mundo em malha aberta',
          f'{ma["n_inicios"]} trechos de partidas novas, ações reais; 1 unidade de x = 54,4 m',
          'e', s, 'erro de posição (unid. do campo)', ypos=True, zero=True, xmax=H, endlabels=True, dashlabels=True,
          xlab='passos imaginados (10 passos = 1 s de jogo)', xfmt=lambda v: f'{v:g}')


if __name__ == '__main__':
    figuras_baselines()
    figuras_mundo()
    listar()
