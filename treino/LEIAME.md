# `treino/` — nosso código de treino (sobre o cuju)

O treino roda no **cuju** (GRF bit-exato em lote, CPU ou GPU), com um trainer próprio. O porquê, os
números e as decisões estão em `relatorio/RELATORIO_PREPARACAO.md` e `experimentos/DIARIO.md`.

| Módulo | Papel |
|---|---|
| `features.py` | `obs_v1` (127), `obs_v2` (141, + egocêntricas) e `obs_v3` (171, + a posição relativa dos 10 jogadores): torch em lote para o treino, numpy por dict para a submissão. **Testadas bit a bit** (`testes.py`) |
| `rede.py` | ator-crítico MLP; a normalização da observação é buffer da rede (vai na exportação). `amplia` acrescenta a memória (pesos zero) e a cabeça auxiliar que adivinha o adversário |
| `omega.py` | o Omega Student (aluno do André, outra equipe; ele permitiu) em lote no cuju, como adversário de treino e de avaliação: basta pôr `teams/omega_aluno` (fora do git) em `adversarios_grf` ou `avaliar_grf`. Entradas **testadas bit a bit** contra o numpy dele; nenhum código dele roda no treino |
| `memoria.py` | memória da partida: 22 sinais do adversário e da bola em médias móveis de 6 escalas (132 entradas), em torch (lote) e numpy (agent.py), **testadas bit a bit**; `--set memoria=true aux_adv=0.05` no `ppo.py` |
| `ambiente.py` | o lote do cuju pelo nosso lado: IA (várias dificuldades), self-play e template scripted como adversários, recompensa e shaping, escalonamento |
| `ppo.py` | `python -m treino.ppo --config configs/cuju/<x>.yml [--set k=v ...]` |
| `imitacao.py` | `tudo` (IA do GRF via IDM/VPT) e `template` (agente scriptado, ruído DART) |
| `mundo.py` | `tudo` (modelo de mundo + MPC) e `oraculo` (MPC com o próprio simulador; `--adversario teams/grf_*` simula também o time do GRF MARL) |
| `avaliacao.py` | N partidas completas contra a IA, o template ou outra rede, com seeds fixas |
| `exportar.py` | `.pt` → pasta de submissão (numpy puro + probe); sempre conferir com `arena.check`. Vários `.pt` = um conjunto (média das probabilidades); `--temperatura T` sorteia de softmax(logits/T) mantendo o anticongelamento |
| `seletor.py` | `gera`: submissão com duas redes e uma memória que troca de uma para a outra (probe gravado pelo próprio agente); `avalia`: joga qualquer agent.py no cuju contra a IA, o GRF MARL, o template, estátuas, `random` ou um `.pt` |
| `testes.py` | `python -m treino.testes` |

**Nada daqui vai para a submissão.** O `exportar.py` copia para dentro do `agent.py` exportado as
funções de `features.py` de que o agente precisa. O verificador só deixa importar a própria pasta.

**Fim de partida.** Em `5_vs_5` todo fim é o relógio, e o `done` do cuju não distingue. Decidimos
tratar o fim como **terminal**, com o relógio dentro da observação (`steps_left/3001`): um MDP com o
tempo no estado (Pardo et al., 2018), em que o placar final é o que conta. `--set fim=bootstrap`
faz o contrário (bootstrap com V da observação final) e é a hipótese `b1_bootstrap`.

**Armadilhas do cuju** (custaram tempo):

- Os tensores devolvidos são buffers reaproveitados a cada passo, e `tensor.numpy()` na CPU não
  copia. Para guardar algo, use `.clone()` / `.copy()`.
- Todas as partidas de um lote começam juntas. Sem o `escalonar()` do `ambiente.py`, cada rollout
  veria uma única fase do jogo.
- Com o lote grande, o PPO precisa de muitos minibatches. Com 4, o KL por update foi 0,001 e a
  política não saiu do aleatório (run A0).
