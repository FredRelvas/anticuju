# O r10_de_sopa na arena, 27/11

GRF original, a imagem `anticuju-arena`, no Mac. `arena.match teams/r10_de_sopa <B> -n 20`, os lados alternando,
determinísticos e com o anticongelamento do `agent.py`. Cada partida tem uma seed nova do motor. O r8 é o `my_team`
de 25/11 e o b11 é o `teams/amistoso/DFDM`, com os pesos do `my_team` de 20/11 a 25/11.

| r10_de_sopa contra | partidas | V | E | D | saldo por partida, IC 95% |
|---|---|---|---|---|---|
| r8_jogada02 | 60 | 23 | 16 | 21 | +0,07 [−0,33, +0,46] |
| b11 s1 | 60 | 22 | 20 | 18 | +0,28 [−0,09, +0,66] |
| Omega | 20 | 20 | 0 | 0 | +4,10 [+3,28, +4,92] |

No cuju, com 512 partidas e a seed 777, o Daniel mediu +0,41 [+0,27, +0,55] contra o r8 e +0,69 [+0,56, +0,82]
contra o b11. Os dois ficam dentro ou na beira dos intervalos da arena.
