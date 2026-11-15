# Perfil de estilo dos nossos melhores times

Cuju, determinísticos com o anticongelamento do agent.py; contra template, omega, PassingMain_v2 (64 partidas cada). Médias sobre os 3 adversários, menos o saldo, que vai por adversário.

## Quem é quem

| time | o que é |
|---|---|
| `liga_s1` | +100M de liga, self-play (08/11) |
| `dest_passe` | destilação do PassingMain_v2 (08/11) |
| `M2` | liga, rodada 2, KL 0,05 (12/11) |
| `r4` | liga, rodada 4, KL 0,02 (my_team, 13/11) |
| `r3_semKL` | liga, rodada 3, KL 0 (não passou) |
| `b9_livre` | sem KL, 2,5B, com template e IA (job 338) |
| `b9_livre_organizado` | sem KL, 2,5B, sem template e sem IA (job 340, Daniel) |

## Saldo por partida

| time | × template | × omega | × PassingMain_v2 |
|---|---|---|---|
| `liga_s1` | +9.66 | -4.48 | -1.64 |
| `dest_passe` | +2.58 | -1.56 | +0.41 |
| `M2` | +6.03 | +0.75 | +1.25 |
| `r4` | +8.22 | +1.08 | +1.61 |
| `r3_semKL` | +9.34 | +0.34 | +0.55 |
| `b9_livre` | +15.52 | +0.70 | +0.56 |
| `b9_livre_organizado` | +3.41 | +0.41 | +0.44 |

## A bola e o ataque (por partida)

| time | posse | posse média (s) | trocas de posse | território (x da bola) | bola parada nossa | chutes | passes pedidos | passes certos | linha de fundo | escanteios |
|---|---|---|---|---|---|---|---|---|---|---|
| `liga_s1` | 28% | 3.7 | 68 | +0.01 | 0% | 37.7 | 6 | 86% | 0.8 | 0.6 |
| `dest_passe` | 37% | 5.1 | 60 | +0.12 | 0% | 20.8 | 40 | 68% | 1.3 | 0.7 |
| `M2` | 37% | 5.0 | 64 | +0.11 | 1% | 33.8 | 38 | 66% | 1.0 | 0.6 |
| `r4` | 35% | 4.4 | 70 | +0.10 | 0% | 45.7 | 27 | 66% | 0.9 | 0.5 |
| `r3_semKL` | 29% | 3.8 | 71 | +0.08 | 0% | 53.6 | 8 | 75% | 1.1 | 0.5 |
| `b9_livre` | 26% | 3.7 | 72 | +0.06 | 0% | 47.8 | 11 | 54% | 1.0 | 0.5 |
| `b9_livre_organizado` | 18% | 4.2 | 56 | -0.05 | 0% | 45.0 | 12 | 42% | 1.1 | 0.4 |

## O time sem a bola e o formato

| time | perto da bola (de 4) | enxame (3+ na bola) | distância entre companheiros (m) | x médio j1 | j2 | j3 | j4 | amplitude | pressão na posse deles |
|---|---|---|---|---|---|---|---|---|---|
| `liga_s1` | 2.68 | 64% | 6.6 | -0.03 | -0.05 | -0.06 | -0.04 | 0.03 | 26% |
| `dest_passe` | 1.41 | 13% | 26.6 | +0.04 | +0.06 | -0.25 | -0.17 | 0.31 | 30% |
| `M2` | 1.53 | 17% | 25.6 | +0.07 | +0.06 | -0.27 | -0.17 | 0.34 | 33% |
| `r4` | 1.61 | 19% | 24.2 | +0.04 | +0.05 | -0.26 | -0.18 | 0.32 | 34% |
| `r3_semKL` | 2.07 | 44% | 15.8 | +0.07 | +0.03 | -0.10 | -0.01 | 0.17 | 29% |
| `b9_livre` | 1.78 | 33% | 16.4 | +0.17 | -0.12 | -0.12 | -0.12 | 0.30 | 28% |
| `b9_livre_organizado` | 1.65 | 33% | 16.1 | +0.05 | -0.20 | -0.24 | -0.21 | 0.29 | 20% |

## As ações (fração de todas as decisões)

| time | direções | parado | passe curto | passe longo | passe alto | chute | sprint | drible | carrinho | soltar (dir/sprint/drible) |
|---|---|---|---|---|---|---|---|---|---|---|
| `liga_s1` | 69.0% | 4.2% | 3.9% | 3.7% | 2.3% | 0.9% | 6.7% | 0.0% | 0.0% | 9.3% |
| `dest_passe` | 62.9% | 2.0% | 0.2% | 0.3% | 0.5% | 0.9% | 22.5% | 0.0% | 0.0% | 10.7% |
| `M2` | 65.2% | 2.0% | 0.2% | 0.5% | 0.6% | 1.0% | 20.3% | 0.0% | 0.0% | 10.2% |
| `r4` | 65.5% | 2.1% | 0.1% | 0.7% | 0.6% | 1.1% | 20.1% | 0.0% | 0.0% | 9.7% |
| `r3_semKL` | 38.7% | 14.6% | 4.7% | 3.0% | 4.9% | 6.0% | 10.4% | 0.9% | 0.7% | 16.0% |
| `b9_livre` | 26.9% | 9.5% | 3.1% | 6.5% | 7.5% | 4.9% | 13.7% | 5.6% | 1.2% | 21.0% |
| `b9_livre_organizado` | 31.4% | 10.9% | 9.2% | 3.3% | 4.4% | 5.6% | 15.3% | 5.4% | 1.1% | 13.5% |

## Estilo: ações iguais às de cada referência no mesmo estado

| time | PassingMain_v2 | GKBug_v0 | omega |
|---|---|---|---|
| `liga_s1` | 14% | 12% | 11% |
| `dest_passe` | 48% | 18% | 9% |
| `M2` | 46% | 18% | 9% |
| `r4` | 41% | 19% | 10% |
| `r3_semKL` | 15% | 8% | 10% |
| `b9_livre` | 9% | 6% | 9% |
| `b9_livre_organizado` | 9% | 7% | 8% |

(Times de 1 jogador não têm a medida de estilo: as referências jogam com 4.)
