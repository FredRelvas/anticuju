# Fechamento 25/11 09:35

- campeão (my_team): `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`
- candidatos: r8_jogada02
- exploiters: nenhum

## Candidatos: portão contra o campeão

**Portão contra o campeão `campeao`** (saldo por partida; diferença = candidato − campeão, IC 95%)

### `r8_jogada02`: PASSA

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | +0.25 [+0.02, +0.47] | | ok |
| 9 GRF MARL | +2.57 | +3.07 | +0.51 [+0.33, +0.69] | ok |
| Omega | +2.48 | +2.90 | +0.42 [-0.08, +0.92] | ok |
| template | +12.90 | +13.42 | +0.52 [-0.41, +1.45] | ok |
| reservados | +10.11 | +10.38 | +0.28 [-0.17, +0.73] | ok |
| reservados de estilo | +2.64 | +3.04 | +0.40 [+0.19, +0.61] | ok |
| estilo: ações iguais ao PassingMain_v2 | 40% | 40% | +1 pontos | |



- `r8_jogada02` PASSA: exportado em `teams/r8_jogada02` (exportado em teams/r8_jogada02: agent.py reproduz 800/800 = 100.0% das ações do probe)

## Checagens do começo do projeto: o campeão e quem passa

64 partidas cada, determinístico e com o anticongelamento do agent.py. Saldo por partida.

| time | estátuas | aleatório | IA 0,05 | IA 0,3 | IA 0,6 | IA 0,95 | IA 1,0 | espelhado 0,05 | espelhado 1,0 | maior trecho parado | ação mais usada | alertas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `campeão` | +15.47 | +14.12 | +5.38 | +3.48 | +3.02 | +0.91 | +1.06 | +5.11 | +0.80 | 8.5 s | 32% | nenhum |
| `r8_jogada02` | +14.94 | +14.80 | +5.44 | +3.73 | +3.00 | +1.20 | +0.97 | +5.50 | +1.06 | 11.5 s | 30% | nenhum |

