# Fechamento 22/11 15:44

- campeão (my_team): `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`
- candidatos: r7_lr1e4
- exploiters: nenhum

## Candidatos: portão contra o campeão

**Portão contra o campeão `campeao`** (saldo por partida; diferença = candidato − campeão, IC 95%)

### `r7_lr1e4`: PASSA

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | +0.21 [+0.03, +0.39] | | ok |
| 9 GRF MARL | +2.57 | +2.82 | +0.25 [+0.07, +0.43] | ok |
| Omega | +2.48 | +2.67 | +0.20 [-0.32, +0.71] | ok |
| template | +12.90 | +12.99 | +0.09 [-0.79, +0.98] | ok |
| reservados | +10.11 | +10.20 | +0.09 [-0.37, +0.55] | ok |
| reservados de estilo | +2.64 | +2.89 | +0.25 [+0.04, +0.46] | ok |
| estilo: ações iguais ao PassingMain_v2 | 40% | 40% | -0 pontos | |



- `r7_lr1e4` PASSA: exportado em `teams/r7_lr1e4` (exportado em teams/r7_lr1e4: agent.py reproduz 800/800 = 100.0% das ações do probe)

## Checagens do começo do projeto: o campeão e quem passa

64 partidas cada, determinístico e com o anticongelamento do agent.py. Saldo por partida.

| time | estátuas | aleatório | IA 0,05 | IA 0,3 | IA 0,6 | IA 0,95 | IA 1,0 | espelhado 0,05 | espelhado 1,0 | maior trecho parado | ação mais usada | alertas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `campeão` | +15.47 | +14.12 | +5.38 | +3.48 | +3.02 | +0.91 | +1.06 | +5.11 | +0.80 | 8.5 s | 32% | nenhum |
| `r7_lr1e4` | +15.02 | +15.27 | +4.91 | +3.42 | +2.58 | +1.30 | +0.61 | +5.70 | +1.23 | 9.1 s | 29% | nenhum |

