"""Sonda: o que se observa quando o jogador é entregue à IA do jogo (ação 19 do action_set v2)?

Pergunta: as `sticky_actions` do raw refletem o que a IA "apertou"? Se sim, temos rótulos
de direção/sprint/dribble de graça para imitar a IA. Se não, os rótulos têm de ser inferidos
da dinâmica (velocidade do jogador, eventos de bola).
"""
import torch
import cuju

E = 8
with cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=E, device="cpu", action_set="v2",
                           with_raw=True, seed=3) as b:
    b.reset()
    acoes = torch.full((E, 4), 19, dtype=torch.int32)
    mudou = 0
    nao_zero = 0
    total = 0
    gols = torch.zeros(2, dtype=torch.int64)
    for t in range(3001):
        obs, r, done, info = b.step(acoes)
        raw = b.raw()
        st = raw["sticky_actions"]  # [E, 4, 10]
        nao_zero += int((st.sum(-1) > 0).sum())
        total += st.shape[0] * st.shape[1]
        if t < 3:
            print("t", t, "sticky env0:", st[0].tolist())
        sr = info["score_reward"]
        gols[0] += int((sr > 0).sum())
        gols[1] += int((sr < 0).sum())
    print(f"fração de (env,agente,passo) com alguma sticky ligada sob builtin_ai: {nao_zero / total:.3f}")
    print(f"gols a favor / contra em {E} partidas (IA 0.05 x IA 0.05 via ação 19): {gols.tolist()}")
