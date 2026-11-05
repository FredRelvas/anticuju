# `b7_defesa`: exercícios de contra-ataque sofrido (ideia do Fred, 05/11)

**Estado:** só a ideia; sem plano detalhado nem código. Entra se a liga (`b3_liga_s1`, job 193) não
ensinar o time a voltar.

## Por quê

O campeão 1→4 joga em enxame: os 4 correm juntos para a bola e ninguém segura a defesa (DIARIO, 05/11).
- Contra o template, 3 ou mais dos nossos ficam perto da bola em 50% do tempo, e o zagueiro sobe de
  x = −0,18 para −0,01.
- Contra a IA 1,0, o 1→4 sofre ~50% mais gols que o 1→1 (1,36 contra 0,92).
- Nos vídeos, os jogadores não correm para trás nos contra-ataques.

Motivo provável:
- a rede só aprendeu a ser o jogador da bola (na primeira fase ela controlava 1 jogador);
- a IA 0,05 quase não contra-ataca, então deixar a defesa vazia nunca custou gol no treino.

Não é a `b5`: o "defensor" da `b5` é um **adversário** de sparring. Aqui é o **nosso** time que treina defesa.

## A ideia

**Cenário próprio de contra-ataque sofrido.** É "metade do campo" no tempo e no espaço:
- o adversário começa com a bola no meio-campo ou no nosso campo;
- os nossos 4 começam "pegos" lá na frente;
- o episódio termina num gol, na recuperação da bola, na bola fora ou depois de ~30 s (300 passos).

O cuju aceita cenários no formato do GRF (`cuju/scenarios.py`): `AddPlayer`, `SetBallPosition`,
`end_episode_on_score`, `end_episode_on_possession_change`, `end_episode_on_out_of_play`,
`game_duration` e `right_team_difficulty`. Num arquivo de cenário as posições são fixas, então são 4 a
6 variações: bola pela esquerda, pelo centro e pela direita; 2 contra 1, 3 contra 2. O espelho pronto
para olhar é o `academy_counterattack_easy/hard` do GRF.

**Atacantes:**
- IA do jogo a 0,95–1,0;
- template;
- o próprio campeão como atacante (`.pt` fixo no pool);
- GRF MARL (não integrado ao cuju; só se der tempo).

**Recompensa no exercício** (aprovada pelo Fred):

| Como o exercício termina | Recompensa |
|---|---|
| gol sofrido | −1 |
| recuperamos a bola (inclusive o nosso goleiro) | +1 |
| eles chutam para fora (tiro de meta ou lateral para nós) | +1 |
| afastamos a bola para o campo deles | +0,5 |
| nós a mandamos para fora pela lateral | 0 (parou o ataque, mas a bola volta para eles) |
| escanteio para eles | −0,3 |
| 30 s sem sofrer gol | +0,3 |

Recompensar "bola fora" sem distinguir quem e onde ensinaria o chutão que devolve a bola: lateral e
escanteio são deles.

**Não treinar só defesa.** O exercício entra como ~25% do lote, misturado com partidas normais (como a
liga mistura adversários). Treinar só o exercício esquece o ataque, ou cria o enxame ao contrário (os 4
correndo para trás).

## Bateria

- **Braço:** a mistura da liga + 25% de exercícios, 100M a partir do campeão (~1h30 na 4090).
- **Controle:** o `b3_liga_s1` (mesmo ponto de partida, orçamento e adversários, sem os exercícios).
- **Critério:**
  - contra a IA 1,0, sofrer menos que 1,36 gols por partida sem perder saldo;
  - `x_j4` mais atrás e `enxame` menor;
  - na arena, vencer o 1→4 e o template.

## Código que falta (~meio dia, com miniatura na CPU)

1. Os arquivos de cenário (ex.: `experimentos/cenarios/contra_ataque_*.py`) e os bundles
   (`scenarios.build_bundle`).
2. `treino/ambiente.py`:
   - `frac_exercicio` misturando os bundles no lote;
   - as recompensas da tabela, classificando o fim por `ball_owned_team`, `game_mode` e posição da bola;
   - o fim do exercício como **truncamento** (bootstrap com V da última observação, a opção
     `fim='bootstrap'` que já existe), para o crítico não confundir o exercício com o fim da partida.
3. `treino/avaliacao.py`: taxa de exercícios defendidos sem sofrer gol.
4. Uma entrada em `baterias/` (YAML) e a linha no `baterias/README.md`.
