# Fechamento 26/11 15:46

- campeão (my_team): `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`
- candidatos: r10_de_r8
- exploiters: nenhum

## Candidatos: portão contra o campeão

**Portão contra o campeão `campeao`** (saldo por partida; diferença = candidato − campeão, IC 95%)

### `r10_de_r8`: PASSA

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | +0.57 [+0.36, +0.77] | | ok |
| 9 GRF MARL | +2.57 | +2.99 | +0.42 [+0.24, +0.60] | ok |
| Omega | +2.48 | +2.84 | +0.36 [-0.14, +0.86] | ok |
| template | +12.90 | +13.37 | +0.47 [-0.43, +1.37] | ok |
| reservados | +10.11 | +10.17 | +0.07 [-0.39, +0.52] | ok |
| reservados de estilo | +2.64 | +3.11 | +0.47 [+0.26, +0.67] | ok |
| estilo: ações iguais ao PassingMain_v2 | 40% | 41% | +1 pontos | |



- `r10_de_r8` PASSA: exportado em `teams/r10_de_r8` (exportado em teams/r10_de_r8: agent.py reproduz 800/800 = 100.0% das ações do probe)

## Checagens do começo do projeto: o campeão e quem passa

64 partidas cada, determinístico e com o anticongelamento do agent.py. Saldo por partida.

| time | estátuas | aleatório | IA 0,05 | IA 0,3 | IA 0,6 | IA 0,95 | IA 1,0 | espelhado 0,05 | espelhado 1,0 | maior trecho parado | ação mais usada | alertas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `campeão` | +15.47 | +14.12 | +5.38 | +3.48 | +3.02 | +0.91 | +1.06 | +5.11 | +0.80 | 8.5 s | 32% | nenhum |
| `r10_de_r8` | +14.56 | +14.81 | +5.97 | +3.50 | +3.44 | +1.39 | +1.38 | +5.48 | +1.03 | 9.1 s | 29% | nenhum |

