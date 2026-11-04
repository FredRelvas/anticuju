# Ideia guardada: jogar normal e, ganhando, virar estátua

**Status:** em espera (04/11/2026). Não é uma bateria de treino: é uma tática da submissão (`agent.py`).
Proposta do Fred.

**A ideia.** O agente joga normalmente. Quando estiver ganhando e com a bola, para de se mexer e segura
a bola parada, para o adversário não ter como empatar. É a tática de "fazer cera" levada ao extremo.

**Por que pode funcionar** (DIARIO, 03/11; `relatorio/dados/b2_imitacao/v2_estatua_aleatorio.json`):
um time inteiro de estátuas, no cuju, contra:

| adversário | placar médio |
|---|---|
| IA 0,05 | 0 – 0 em todas as partidas: a IA nunca vem buscar a bola parada |
| os nossos agentes **sem** o anticongelamento v2 | ~0 – 0,5: eles também não vão buscar |
| os nossos agentes **com** o anticongelamento v2 | 0 – 2,4 (1 jogador) e 0 – 0,9 (`b1_gamma997`) |
| template | 0 – 7,0: ele vai na bola e toma |

Ou seja: funciona contra quem não vai buscar a bola parada (a IA e agentes treinados só contra ela,
como os nossos eram antes do v2) e é desastrosa contra quem vai (o template, o nosso v2).

**Como testar, se houver tempo.**
1. No `agent.py`: com o placar a favor e a bola no nosso pé, devolver a ação 0 (ou 14), em vez da rede.
   O placar está no dict bruto (`obs["score"]`).
2. Medir na arena contra o template, a IA, o `random` e as versões nossas com e sem o anticongelamento:
   ganha pontos onde estávamos ganhando, ou perde a vantagem?
3. Variante mais segura: só segurar a bola nos últimos minutos (`obs["steps_left"]`), quando o
   adversário tem menos tempo para tomar a bola.

**Riscos.** Contra um adversário que pressiona, entregar a bola parada é pior que jogar. O verificador
avisa quando uma ação passa de 90% do total (não reprova). E é anti-jogo: vale perguntar ao professor
se é aceitável no torneio.
