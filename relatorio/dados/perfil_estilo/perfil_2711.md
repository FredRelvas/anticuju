# Perfil de estilo dos nossos melhores times

Cuju, determinísticos com o anticongelamento do agent.py; contra template, omega, PassingMain_v2 (32 partidas cada). Médias sobre os 3 adversários, menos o saldo, que vai por adversário.

## Quem é quem

| time | o que é |
|---|---|
| `r4` | liga, rodada 4, KL 0,02 (my_team, 13/11) |
| `b11` | treino longo do r4, γ 0,997 (20/11) |
| `r8` | b11 + 1,5B com passe e gol de jogada (my_team, 25/11) |
| `r10_de_sopa` | sopa de 4 + 1,5B (27/11) |

## Saldo por partida

| time | × template | × omega | × PassingMain_v2 |
|---|---|---|---|
| `r4` | +8.53 | +1.47 | +1.62 |
| `b11` | +14.09 | +2.38 | +2.88 |
| `r8` | +13.22 | +3.00 | +3.69 |
| `r10_de_sopa` | +14.31 | +3.44 | +3.78 |

## A bola e o ataque (por partida)

| time | posse | posse média (s) | trocas de posse | território (x da bola) | bola parada nossa | chutes | passes pedidos | passes certos | linha de fundo | escanteios |
|---|---|---|---|---|---|---|---|---|---|---|
| `r4` | 35% | 4.4 | 70 | +0.09 | 0% | 47.5 | 28 | 69% | 1.0 | 0.5 |
| `b11` | 37% | 4.4 | 74 | +0.14 | 0% | 40.6 | 36 | 65% | 0.7 | 0.6 |
| `r8` | 37% | 4.4 | 76 | +0.14 | 0% | 36.2 | 42 | 76% | 0.6 | 0.6 |
| `r10_de_sopa` | 38% | 4.4 | 77 | +0.16 | 0% | 40.2 | 39 | 81% | 0.7 | 0.8 |

## O time sem a bola e o formato

| time | perto da bola (de 4) | enxame (3+ na bola) | distância entre companheiros (m) | x médio j1 | j2 | j3 | j4 | amplitude | pressão na posse deles |
|---|---|---|---|---|---|---|---|---|---|
| `r4` | 1.63 | 20% | 24.0 | +0.03 | +0.04 | -0.27 | -0.19 | 0.32 | 34% |
| `b11` | 1.65 | 19% | 24.5 | +0.09 | +0.10 | -0.28 | -0.17 | 0.38 | 36% |
| `r8` | 1.65 | 19% | 25.5 | +0.09 | +0.10 | -0.29 | -0.16 | 0.39 | 39% |
| `r10_de_sopa` | 1.67 | 21% | 24.6 | +0.11 | +0.11 | -0.25 | -0.15 | 0.36 | 38% |

## As ações (fração de todas as decisões)

| time | direções | parado | passe curto | passe longo | passe alto | chute | sprint | drible | carrinho | soltar (dir/sprint/drible) |
|---|---|---|---|---|---|---|---|---|---|---|
| `r4` | 65.6% | 2.2% | 0.1% | 0.8% | 0.6% | 1.2% | 19.8% | 0.0% | 0.0% | 9.7% |
| `b11` | 71.9% | 1.3% | 0.1% | 0.2% | 0.5% | 0.9% | 15.3% | 0.1% | 0.0% | 9.7% |
| `r8` | 68.1% | 2.1% | 0.1% | 0.5% | 0.7% | 0.7% | 20.6% | 0.0% | 0.0% | 7.3% |
| `r10_de_sopa` | 69.8% | 1.9% | 0.2% | 0.2% | 0.4% | 1.1% | 17.8% | 0.0% | 0.0% | 8.6% |

## Estilo: ações iguais às de cada referência no mesmo estado

| time | PassingMain_v2 | GKBug_v0 | omega |
|---|---|---|---|
| `r4` | 41% | 19% | 10% |
| `b11` | 42% | 19% | 10% |
| `r8` | 42% | 17% | 9% |
| `r10_de_sopa` | 43% | 18% | 9% |

(Times de 1 jogador não têm a medida de estilo: as referências jogam com 4.)
