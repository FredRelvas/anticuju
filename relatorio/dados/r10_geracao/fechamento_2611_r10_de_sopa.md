# Fechamento 26/11 15:04

- campeão (my_team): `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`
- candidatos: r10_de_sopa
- exploiters: nenhum

## Candidatos: portão contra o campeão

**Portão contra o campeão `campeao`** (saldo por partida; diferença = candidato − campeão, IC 95%)

### `r10_de_sopa`: PASSA

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | +0.62 [+0.44, +0.81] | | ok |
| 9 GRF MARL | +2.57 | +3.12 | +0.56 [+0.37, +0.75] | ok |
| Omega | +2.48 | +3.02 | +0.54 [+0.02, +1.06] | ok |
| template | +12.90 | +13.44 | +0.54 [-0.34, +1.42] | ok |
| reservados | +10.11 | +10.46 | +0.35 [-0.11, +0.81] | ok |
| reservados de estilo | +2.64 | +3.07 | +0.43 [+0.22, +0.65] | ok |
| estilo: ações iguais ao PassingMain_v2 | 40% | 40% | +0 pontos | |



- `r10_de_sopa` PASSA: exportado em `teams/r10_de_sopa` (exportado em teams/r10_de_sopa: agent.py reproduz 800/800 = 100.0% das ações do probe)

## Checagens do começo do projeto: o campeão e quem passa

64 partidas cada, determinístico e com o anticongelamento do agent.py. Saldo por partida.

| time | estátuas | aleatório | IA 0,05 | IA 0,3 | IA 0,6 | IA 0,95 | IA 1,0 | espelhado 0,05 | espelhado 1,0 | maior trecho parado | ação mais usada | alertas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `campeão` | +15.47 | +14.12 | +5.38 | +3.48 | +3.02 | +0.91 | +1.06 | +5.11 | +0.80 | 8.5 s | 32% | nenhum |
| `r10_de_sopa` | +14.50 | +15.39 | +5.52 | +3.39 | +2.78 | +0.97 | +0.72 | +5.86 | +1.17 | 9.7 s | 30% | nenhum |

