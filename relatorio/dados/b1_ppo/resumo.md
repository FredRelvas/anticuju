| run | seeds | passos (M) | min | passos/s | saldo×IA fim | saldo×IA melhor | melhor em (M) | saldo×template fim | posse nossa | posse deles | disputa | pressionamos | trocas de posse | bola parada c/ eles | território | chutes/partida | passes/partida | passes certos | enxame | amplitude papéis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1_agentes1 | 1 | 99.9 | 105 | 1.58e+04 | 6.78 | 6.78 | 99.9 | -0.0156 | 0.449 | 0.305 | 0.0696 | 0.0611 | 22 | 0.0139 | -0.0357 | 51.6 | 0.578 | 1 | 0.0393 | 0.193 |
| b1_bootstrap | 1 | 99.9 | 109 | 1.53e+04 | 0.484 | 0.859 | 89.1 | -3.48 | 0.235 | 0.572 | 0.0428 | 0.0164 | 16.8 | 0.308 | -0.146 | 0.391 | 0 |  | 0.022 | 0.211 |
| b1_gamma997 | 1 | 99.9 | 107 | 1.55e+04 | 2.55 | 2.77 | 94.4 | -3.84 | 0.319 | 0.462 | 0.053 | 0.0228 | 20.1 | 0.195 | -0.0681 | 24.7 | 0.0781 | 0.8 | 0.0205 | 0.27 |
| b1_mb256 | 1 | 99.9 | 129 | 1.29e+04 | 0.609 | 0.625 | 73.4 | -4.27 | 0.145 | 0.559 | 0.0262 | 0.0205 | 16.5 | 0.247 | -0.245 | 1.58 | 0.375 | 0.583 | 0.0428 | 0.336 |
| b1_ref | 1 | 99.9 | 107 | 1.55e+04 | 0.984 | 1.05 | 83.9 | -3.83 | 0.234 | 0.585 | 0.0651 | 0.0193 | 17 | 0.318 | -0.161 | 0.906 | 0.0312 | 1 | 0.04 | 0.148 |
| b1_shaping | 1 | 99.9 | 108 | 1.55e+04 | 1.7 | 1.95 | 78.6 | -3.09 | 0.415 | 0.324 | 0.0792 | 0.0431 | 26.2 | 0.0207 | 0.105 | 0 | 0.0625 | 1 | 0.0215 | 0.182 |

**Hipóteses:**

- **b1_agentes1**: Controlar 1 jogador (troca dinâmica, como no Kaggle) — os outros 3 são IA fraca.
- **b1_bootstrap**: Fim de partida como truncamento (bootstrap com V(obs final)) em vez de terminal.
- **b1_gamma997**: γ=0,997 (horizonte ~33 s de jogo) — GRF/Kaggle costumam usar 0,993-0,997.
- **b1_mb256**: 256 minibatches de 4k (1.024 passos por update): mais aprendizado por amostra, update mais caro.
- **b1_ref**: Referência.
- **b1_shaping**: Shaping denso: posse ±0,001/passo, avanço da bola 0,5·dx com posse, perda de bola -0,05. Motivo observado (v0, 01/11): a IA fica PARADA com a bola na frente da nossa área e os nossos jogadores não disputam — bola imóvel com o adversário em 13,4% dos passos, trechos de até 3,8 min.
