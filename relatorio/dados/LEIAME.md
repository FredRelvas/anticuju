# Dados versionados dos resultados

`runs/` fica fora do git. Aqui entra só o **mínimo** que sustenta uma figura ou tabela do relatório e
que o diário não substitui. Tentativas e números intermediários ficam registrados no
`experimentos/DIARIO.md`.

## `preparacao/` (Mac M4, 31/10/2026)

| Arquivo | Por que está aqui |
|---|---|
| `v0.pt` | o checkpoint do v0 (melhor do baseline B): o enunciado pede o agente final contra as versões anteriores dele |
| `A_ppo_zero_avaliacao.csv`, `B_bc_ppo_avaliacao.csv` | as curvas de "PPO do zero contra imitação + PPO" (saldo, gols e V/E/D a cada avaliação, contra a IA), para redesenhar a figura no relatório final |

Usar o v0 como adversário ou submissão: `python -m treino.exportar relatorio/dados/preparacao/v0.pt --saida teams/v0`.

## `b0_infra_5070ti/` (RTX 5070 Ti de um colaborador, 02/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `vazao.csv` | vazão crua do cuju e do treino PPO por `n_envs`, memória da GPU, custo do `escalonar` e da avaliação: a tabela de hardware e tempo do relatório |
| `paridade_avaliacao.csv` | a curva do PPO do zero com 4.096 × 64 na GPU, para comparar com `preparacao/A_ppo_zero_avaliacao.csv` (160 × 128 na CPU) |

## Baterias

O `python -m baterias.resumir runs/<bateria> --diario` grava aqui `<bateria>/resumo.md` e
`resumo_bateria.csv` (a tabela comparativa). Os checkpoints dos campeões entram quando forem para o
relatório.
