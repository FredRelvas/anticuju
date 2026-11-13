# Perfil de estilo dos nossos melhores times

Cuju, determinísticos com o anticongelamento do agent.py; contra template, omega, PassingMain_v2 (64 partidas cada). Médias sobre os 3 adversários, menos o saldo, que vai por adversário.

## Quem é quem

| time | o que é |
|---|---|
| `v2_s1` | imitar o template + PPO, 1 jogador (04/11) |
| `1para4_s3` | +100M com os 4 jogadores (07/11) |
| `liga_s1` | +100M de liga, self-play (08/11) |
| `dest_passe` | destilação do PassingMain_v2 (08/11) |
| `kl_fixo_s2` | +100M de PPO com KL 0,2 (09/11) |
| `geracao2` | geração 2 (10/11; não foi my_team) |
| `M1` | liga, rodada 1, KL 0,1 (12/11) |
| `M2` | liga, rodada 2, KL 0,05 (12/11) |
| `r3_semKL` | liga, rodada 3, KL 0 (não passou) |
| `r4` | liga, rodada 4, KL 0,02 (my_team, 13/11) |

## Saldo por partida

| time | × template | × omega | × PassingMain_v2 |
|---|---|---|---|
| `v2_s1` | +2.73 | -3.45 | -2.19 |
| `1para4_s3` | +4.77 | -5.59 | -4.20 |
| `liga_s1` | +9.66 | -4.48 | -1.64 |
| `dest_passe` | +2.58 | -1.56 | +0.41 |
| `kl_fixo_s2` | +4.30 | -0.41 | +0.92 |
| `geracao2` | +3.91 | -0.23 | +1.31 |
| `M1` | +4.53 | +0.02 | +1.56 |
| `M2` | +6.03 | +0.75 | +1.25 |
| `r3_semKL` | +9.34 | +0.34 | +0.55 |
| `r4` | +8.22 | +1.08 | +1.61 |

## A bola e o ataque (por partida)

| time | posse | posse média (s) | trocas de posse | território (x da bola) | bola parada nossa | chutes | passes pedidos | passes certos | linha de fundo | escanteios |
|---|---|---|---|---|---|---|---|---|---|---|
| `v2_s1` | 34% | 4.2 | 60 | -0.08 | 0% | 25.2 | 2 | 93% | 0.4 | 0.4 |
| `1para4_s3` | 30% | 4.2 | 56 | -0.06 | 0% | 22.6 | 0 | 50% | 0.5 | 0.4 |
| `liga_s1` | 28% | 3.7 | 68 | +0.01 | 0% | 37.7 | 6 | 86% | 0.8 | 0.6 |
| `dest_passe` | 37% | 5.1 | 60 | +0.12 | 0% | 20.8 | 40 | 68% | 1.3 | 0.7 |
| `kl_fixo_s2` | 37% | 5.2 | 61 | +0.11 | 0% | 28.3 | 31 | 67% | 1.2 | 0.8 |
| `geracao2` | 38% | 5.4 | 61 | +0.13 | 1% | 30.9 | 32 | 68% | 1.4 | 0.7 |
| `M1` | 36% | 5.0 | 63 | +0.10 | 1% | 30.1 | 36 | 65% | 1.3 | 0.7 |
| `M2` | 37% | 5.0 | 64 | +0.11 | 1% | 33.8 | 38 | 66% | 1.0 | 0.6 |
| `r3_semKL` | 29% | 3.8 | 71 | +0.08 | 0% | 53.6 | 8 | 75% | 1.1 | 0.5 |
| `r4` | 35% | 4.4 | 70 | +0.10 | 0% | 45.7 | 27 | 66% | 0.9 | 0.5 |

## O time sem a bola e o formato

| time | perto da bola (de 4) | enxame (3+ na bola) | distância entre companheiros (m) | x médio j1 | j2 | j3 | j4 | amplitude | pressão na posse deles |
|---|---|---|---|---|---|---|---|---|---|
| `v2_s1` | 1.46 | 7% | 19.4 | -0.08 | -0.08 | -0.18 | -0.21 | 0.14 | 24% |
| `1para4_s3` | 1.88 | 40% | 8.7 | -0.03 | -0.07 | -0.09 | -0.05 | 0.06 | 18% |
| `liga_s1` | 2.68 | 64% | 6.6 | -0.03 | -0.05 | -0.06 | -0.04 | 0.03 | 26% |
| `dest_passe` | 1.41 | 13% | 26.6 | +0.04 | +0.06 | -0.25 | -0.17 | 0.31 | 30% |
| `kl_fixo_s2` | 1.44 | 13% | 26.0 | +0.06 | +0.08 | -0.25 | -0.19 | 0.33 | 31% |
| `geracao2` | 1.47 | 14% | 26.3 | +0.07 | +0.09 | -0.24 | -0.18 | 0.33 | 32% |
| `M1` | 1.48 | 15% | 26.1 | +0.05 | +0.08 | -0.27 | -0.21 | 0.35 | 32% |
| `M2` | 1.53 | 17% | 25.6 | +0.07 | +0.06 | -0.27 | -0.17 | 0.34 | 33% |
| `r3_semKL` | 2.07 | 44% | 15.8 | +0.07 | +0.03 | -0.10 | -0.01 | 0.17 | 29% |
| `r4` | 1.61 | 19% | 24.2 | +0.04 | +0.05 | -0.26 | -0.18 | 0.32 | 34% |

## As ações (fração de todas as decisões)

| time | direções | parado | passe curto | passe longo | passe alto | chute | sprint | drible | carrinho | soltar (dir/sprint/drible) |
|---|---|---|---|---|---|---|---|---|---|---|
| `v2_s1` | 98.8% | 0.0% | 0.0% | 0.1% | 0.0% | 1.0% | 0.0% | 0.0% | 0.0% | 0.1% |
| `1para4_s3` | 67.0% | 3.0% | 0.9% | 4.2% | 0.1% | 0.9% | 0.0% | 0.0% | 4.4% | 19.5% |
| `liga_s1` | 69.0% | 4.2% | 3.9% | 3.7% | 2.3% | 0.9% | 6.7% | 0.0% | 0.0% | 9.3% |
| `dest_passe` | 62.9% | 2.0% | 0.2% | 0.3% | 0.5% | 0.9% | 22.5% | 0.0% | 0.0% | 10.7% |
| `kl_fixo_s2` | 64.8% | 1.6% | 0.1% | 0.3% | 0.4% | 0.7% | 21.0% | 0.0% | 0.0% | 11.1% |
| `geracao2` | 65.1% | 1.3% | 0.2% | 0.2% | 0.4% | 0.9% | 20.9% | 0.0% | 0.0% | 11.0% |
| `M1` | 65.7% | 1.3% | 0.2% | 0.4% | 0.5% | 0.7% | 19.9% | 0.0% | 0.0% | 11.2% |
| `M2` | 65.2% | 2.0% | 0.2% | 0.5% | 0.6% | 1.0% | 20.3% | 0.0% | 0.0% | 10.2% |
| `r3_semKL` | 38.7% | 14.6% | 4.7% | 3.0% | 4.9% | 6.0% | 10.4% | 0.9% | 0.7% | 16.0% |
| `r4` | 65.5% | 2.1% | 0.1% | 0.7% | 0.6% | 1.1% | 20.1% | 0.0% | 0.0% | 9.7% |

## Estilo: ações iguais às de cada referência no mesmo estado

| time | PassingMain_v2 | GKBug_v0 | omega |
|---|---|---|---|
| `v2_s1` | nan% | nan% | nan% |
| `1para4_s3` | 11% | 9% | 4% |
| `liga_s1` | 14% | 12% | 11% |
| `dest_passe` | 48% | 18% | 9% |
| `kl_fixo_s2` | 46% | 19% | 9% |
| `geracao2` | 45% | 19% | 8% |
| `M1` | 45% | 19% | 9% |
| `M2` | 46% | 18% | 9% |
| `r3_semKL` | 15% | 8% | 10% |
| `r4` | 41% | 19% | 10% |

(Times de 1 jogador não têm a medida de estilo: as referências jogam com 4.)
