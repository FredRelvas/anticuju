# Perfil de estilo dos nossos melhores times

Cuju, determinísticos com o anticongelamento do agent.py; contra template, omega, PassingMain_v2 (64 partidas cada). Médias sobre os 3 adversários, menos o saldo, que vai por adversário.

## Quem é quem

| time | o que é |
|---|---|
| `b11` | treino longo, γ 0,997 (my_team 20/11) |
| `r8` | passe e gol de jogada (my_team 25/11) |
| `r10` | sopa + 1,5B (my_team 29/11) |

## Saldo por partida

| time | × template | × omega | × PassingMain_v2 |
|---|---|---|---|
| `b11` | +13.67 | +1.81 | +2.59 |
| `r8` | +13.31 | +2.95 | +3.52 |
| `r10` | +13.89 | +3.42 | +3.59 |

## A bola e o ataque (por partida)

| time | posse | posse média (s) | trocas de posse | território (x da bola) | bola parada nossa | chutes | passes pedidos | passes certos | linha de fundo | escanteios |
|---|---|---|---|---|---|---|---|---|---|---|
| `b11` | 37% | 4.5 | 73 | +0.13 | 0% | 39.1 | 36 | 66% | 0.7 | 0.6 |
| `r8` | 38% | 4.5 | 74 | +0.16 | 0% | 37.0 | 45 | 75% | 0.7 | 0.6 |
| `r10` | 37% | 4.4 | 76 | +0.15 | 0% | 40.0 | 39 | 80% | 0.7 | 0.7 |

## O time sem a bola e o formato

| time | perto da bola (de 4) | enxame (3+ na bola) | distância entre companheiros (m) | x médio j1 | j2 | j3 | j4 | amplitude | pressão na posse deles |
|---|---|---|---|---|---|---|---|---|---|
| `b11` | 1.64 | 20% | 24.3 | +0.09 | +0.09 | -0.29 | -0.16 | 0.38 | 36% |
| `r8` | 1.63 | 19% | 25.7 | +0.10 | +0.11 | -0.28 | -0.15 | 0.39 | 38% |
| `r10` | 1.66 | 20% | 24.6 | +0.10 | +0.11 | -0.26 | -0.14 | 0.37 | 38% |

## As ações (fração de todas as decisões)

| time | direções | parado | passe curto | passe longo | passe alto | chute | sprint | drible | carrinho | soltar (dir/sprint/drible) |
|---|---|---|---|---|---|---|---|---|---|---|
| `b11` | 71.8% | 1.3% | 0.1% | 0.2% | 0.5% | 0.9% | 15.3% | 0.1% | 0.0% | 9.7% |
| `r8` | 68.0% | 2.1% | 0.1% | 0.4% | 0.7% | 0.7% | 20.6% | 0.0% | 0.0% | 7.4% |
| `r10` | 69.7% | 1.9% | 0.2% | 0.2% | 0.4% | 1.0% | 17.7% | 0.0% | 0.0% | 8.8% |

## Estilo: ações iguais às de cada referência no mesmo estado

| time | PassingMain_v2 | GKBug_v0 | omega |
|---|---|---|---|
| `b11` | 42% | 19% | 10% |
| `r8` | 42% | 18% | 9% |
| `r10` | 43% | 18% | 9% |

(Times de 1 jogador não têm a medida de estilo: as referências jogam com 4.)
