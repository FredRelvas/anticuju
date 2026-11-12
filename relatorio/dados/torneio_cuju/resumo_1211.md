| candidato | média × 9 GRF MARL | pior dos 9 | Omega | template | × M1 | × principal_r2 | × geracao2 | × my_team_0911 |
|---|---|---|---|---|---|---|---|---|
| M1 | +1.48 [+1.36, +1.59] | +0.06 (defense_v3) | +0.45 [+0.14, +0.75] | +4.42 [+4.08, +4.76] | — | -0.25 [-0.43, -0.06] | +0.48 [+0.30, +0.67] | +0.66 [+0.48, +0.84] |
| principal_r2 | +1.64 [+1.53, +1.75] | +0.56 (defense_v3) | +0.91 [+0.59, +1.24] | +5.98 [+5.60, +6.37] | +0.25 [+0.06, +0.43] | — | +0.55 [+0.36, +0.74] | +0.75 [+0.57, +0.93] |
| geracao2 | +1.32 [+1.21, +1.43] | +0.01 (defense_v3) | -0.05 [-0.34, +0.25] | +3.59 [+3.26, +3.93] | -0.48 [-0.67, -0.30] | -0.55 [-0.74, -0.36] | — | +0.16 [-0.02, +0.35] |
| my_team_0911 | +1.26 [+1.16, +1.37] | +0.03 (defense_v3) | -0.39 [-0.73, -0.05] | +4.09 [+3.76, +4.41] | -0.66 [-0.84, -0.48] | -0.75 [-0.93, -0.57] | -0.16 [-0.35, +0.02] | — |

Saldo por partida do candidato da linha, IC 95%; partidas por par: [128, 256]. Contra o GRF MARL, a média é sobre as partidas dos 9 juntas.

**Vício e estilo.** Os reservados nunca entram no treino; o estilo é medido nos jogos contra eles.

| candidato | média × reservados | × liga_s1 | × 1para4_s3 | × v2_s1 | ações iguais a PassingMain_v2 | ações iguais a GKBug_v0 | ações iguais a omega |
|---|---|---|---|---|---|---|---|
| M1 | +6.92 [+6.66, +7.17] | +3.15 [+2.92, +3.38] | +8.32 [+8.05, +8.58] | +9.29 [+8.92, +9.66] | 43% | 20% | 9% |
| principal_r2 | +7.68 [+7.41, +7.95] | +3.61 [+3.36, +3.86] | +8.97 [+8.68, +9.26] | +10.46 [+10.09, +10.83] | 42% | 19% | 9% |
| geracao2 | +6.27 [+6.02, +6.51] | +2.80 [+2.57, +3.04] | +7.43 [+7.13, +7.72] | +8.57 [+8.24, +8.89] | 43% | 20% | 9% |
| my_team_0911 | +6.53 [+6.28, +6.78] | +2.64 [+2.43, +2.86] | +8.06 [+7.77, +8.35] | +8.88 [+8.57, +9.19] | 43% | 21% | 9% |

**Portão contra o campeão `M1`** (saldo por partida; diferença = candidato − campeão, IC 95%)

### `principal_r2`: PASSA

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | +0.25 [+0.06, +0.43] | | ok |
| 9 GRF MARL | +1.48 | +1.64 | +0.16 [+0.00, +0.33] | ok |
| Omega | +0.45 | +0.91 | +0.47 [+0.02, +0.91] | ok |
| template | +4.42 | +5.98 | +1.56 [+1.05, +2.08] | ok |
| reservados | +6.92 | +7.68 | +0.76 [+0.39, +1.14] | ok |
| estilo: ações iguais ao PassingMain_v2 | 43% | 42% | -1 pontos | |

### `geracao2`: NÃO PASSA (não vence o campeão, piora contra Omega, piora contra template, piora contra reservados)

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | -0.48 [-0.67, -0.30] | | NÃO VENCE |
| 9 GRF MARL | +1.48 | +1.32 | -0.15 [-0.32, +0.01] | ok |
| Omega | +0.45 | -0.05 | -0.49 [-0.92, -0.07] | PIORA |
| template | +4.42 | +3.59 | -0.83 [-1.30, -0.35] | PIORA |
| reservados | +6.92 | +6.27 | -0.65 [-1.00, -0.30] | PIORA |
| estilo: ações iguais ao PassingMain_v2 | 43% | 43% | -0 pontos | |

### `my_team_0911`: NÃO PASSA (não vence o campeão, piora contra 9 GRF MARL, piora contra Omega, piora contra reservados)

| contra | campeão | candidato | diferença | |
|---|---|---|---|---|
| confronto direto | — | -0.66 [-0.84, -0.48] | | NÃO VENCE |
| 9 GRF MARL | +1.48 | +1.26 | -0.21 [-0.37, -0.06] | PIORA |
| Omega | +0.45 | -0.39 | -0.84 [-1.29, -0.38] | PIORA |
| template | +4.42 | +4.09 | -0.34 [-0.81, +0.14] | ok |
| reservados | +6.92 | +6.53 | -0.39 [-0.75, -0.03] | PIORA |
| estilo: ações iguais ao PassingMain_v2 | 43% | 43% | -0 pontos | |

