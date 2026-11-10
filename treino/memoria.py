"""Memória da partida: médias móveis de sinais do adversário e da bola, em várias escalas de tempo (DIARIO, 10/11).

A rede do my_team só vê o instante atual. Para reconhecer o estilo de um adversário (quem segura a bola parada,
quem joga recuado, quem pressiona) ela precisa do passado da partida. A memória fica na ENTRADA da rede:
22 sinais do time, iguais para os nossos 4 jogadores, viram médias móveis exponenciais com meias-vidas de 4 a
1024 passos (0,4 s a 1,7 min) e mais a média da partida inteira (6 escalas, 132 entradas). O PPO não muda:
a memória é parte da observação, como um frame stack, e o estado é só a média de cada escala.

Detalhes que importam:
- cada média começa como média simples (alfa = max(alfa_h, 1/n)), então nada fica puxado para zero no começo;
- os sinais não mudam com o espelho de cima para baixo (só |y|, normas, x e posse), então as partidas espelhadas
  do treino não precisam refletir a memória;
- a mesma conta roda em torch (lote, treino) e em numpy (um dict, no agent.py exportado), em float32 e na mesma
  ordem de operações. O `treino/testes.py` confere bit a bit.

`MEIAS_VIDAS`, `N_SINAIS`, `alfas_np` e `sinais_np` são copiados literalmente para o agent.py exportado:
não importe nada além de numpy nelas.
"""
from __future__ import annotations

import numpy as np

MEIAS_VIDAS = (4, 16, 64, 256, 1024, 0)     # em passos (10 passos = 1 s); 0 = média da partida inteira
N_SINAIS = 22
DIM_MEM = len(MEIAS_VIDAS) * N_SINAIS        # 132
NOMES_SINAIS = (
    "bola_x", "bola_y_abs", "bola_z", "bola_vel", "bola_vx",
    "posse_ninguem", "posse_nossa", "posse_deles", "deles_parados_com_bola", "deles_com_bola_no_nosso_campo",
    "bola_parada_modo",
    "deles_x_medio", "deles_x_min", "deles_x_max", "deles_y_abs_medio", "deles_vel_media", "deles_vx_medio",
    "deles_goleiro_x", "deles_dist_bola", "deles_perto_bola",
    "nossos_x_medio", "nossos_dist_bola",
)


def alfas_np():
    """Taxa de cada escala: alfa = 1 - 2^(-1/h); a média da partida inteira tem alfa 0 (sobra o 1/n)."""
    return np.asarray([1.0 - 0.5 ** (1.0 / h) if h else 0.0 for h in MEIAS_VIDAS], dtype=np.float32)


def sinais_np(o):
    """Os 22 sinais de um dict do GRF, na visão do time (qualquer jogador nosso serve: o que entra aqui é igual
    para todos). As somas de 4 são escritas à mão para a ordem das operações ser a mesma do torch."""
    b = np.asarray(o["ball"], dtype=np.float32).reshape(-1)
    bd = np.asarray(o["ball_direction"], dtype=np.float32).reshape(-1)
    lt = np.asarray(o["left_team"], dtype=np.float32).reshape(-1, 2)
    rt = np.asarray(o["right_team"], dtype=np.float32).reshape(-1, 2)
    rd = np.asarray(o["right_team_direction"], dtype=np.float32).reshape(-1, 2)
    dono = int(o["ball_owned_team"])
    modo = int(o["game_mode"])
    um, quarto = np.float32(1.0), np.float32(0.25)
    bvel = np.sqrt(bd[0] * bd[0] + bd[1] * bd[1])
    rx, ry = rt[1:5, 0], rt[1:5, 1]
    dx, dy = rx - b[0], ry - b[1]
    dd = np.sqrt(dx * dx + dy * dy)
    rv = np.sqrt(rd[1:5, 0] * rd[1:5, 0] + rd[1:5, 1] * rd[1:5, 1])
    ay = np.abs(ry)
    perto = (dd < np.float32(0.1)).astype(np.float32)
    lx, ly = lt[1:5, 0] - b[0], lt[1:5, 1] - b[1]
    ld = np.sqrt(lx * lx + ly * ly)
    s = [
        b[0], np.abs(b[1]), b[2], bvel, bd[0],
        um if dono == -1 else np.float32(0.0), um if dono == 0 else np.float32(0.0),
        um if dono == 1 else np.float32(0.0),
        um if (dono == 1 and bvel < np.float32(1e-3)) else np.float32(0.0),
        um if (dono == 1 and b[0] < np.float32(0.0)) else np.float32(0.0),
        um if modo != 0 else np.float32(0.0),
        (rx[0] + rx[1] + rx[2] + rx[3]) * quarto, rx.min(), rx.max(),
        (ay[0] + ay[1] + ay[2] + ay[3]) * quarto,
        (rv[0] + rv[1] + rv[2] + rv[3]) * quarto,
        (rd[1, 0] + rd[2, 0] + rd[3, 0] + rd[4, 0]) * quarto,
        rt[0, 0], dd.min(),
        (perto[0] + perto[1] + perto[2] + perto[3]) * quarto,
        (lt[1, 0] + lt[2, 0] + lt[3, 0] + lt[4, 0]) * quarto, ld.min(),
    ]
    return np.asarray(s, dtype=np.float32)


# ----------------------------------------------------------------------------- torch (treino)

def sinais_torch(raw, c: int):
    """Os 22 sinais em lote, [E, 22], da coluna `c` do raw do cuju (0 = o nosso time; a primeira coluna da
    direita = o time deles na visão dele). Mesma conta de `sinais_np`."""
    import torch
    b = raw["ball"][:, c].float()
    bd = raw["ball_direction"][:, c].float()
    lt = raw["left_team"][:, c].float()
    rt = raw["right_team"][:, c].float()
    rd = raw["right_team_direction"][:, c].float()
    dono = raw["ball_owned_team"][:, c].long()
    modo = raw["game_mode"][:, c].long()
    bvel = torch.sqrt(bd[:, 0] * bd[:, 0] + bd[:, 1] * bd[:, 1])
    rx, ry = rt[:, 1:5, 0], rt[:, 1:5, 1]
    dx, dy = rx - b[:, 0:1], ry - b[:, 1:2]
    dd = torch.sqrt(dx * dx + dy * dy)
    rv = torch.sqrt(rd[:, 1:5, 0] * rd[:, 1:5, 0] + rd[:, 1:5, 1] * rd[:, 1:5, 1])
    ay = ry.abs()
    perto = (dd < 0.1).float()
    lx, ly = lt[:, 1:5, 0] - b[:, 0:1], lt[:, 1:5, 1] - b[:, 1:2]
    ld = torch.sqrt(lx * lx + ly * ly)
    s = [
        b[:, 0], b[:, 1].abs(), b[:, 2], bvel, bd[:, 0],
        (dono == -1).float(), (dono == 0).float(), (dono == 1).float(),
        ((dono == 1) & (bvel < 1e-3)).float(), ((dono == 1) & (b[:, 0] < 0.0)).float(),
        (modo != 0).float(),
        (rx[:, 0] + rx[:, 1] + rx[:, 2] + rx[:, 3]) * 0.25, rx.min(-1).values, rx.max(-1).values,
        (ay[:, 0] + ay[:, 1] + ay[:, 2] + ay[:, 3]) * 0.25,
        (rv[:, 0] + rv[:, 1] + rv[:, 2] + rv[:, 3]) * 0.25,
        (rd[:, 1, 0] + rd[:, 2, 0] + rd[:, 3, 0] + rd[:, 4, 0]) * 0.25,
        rt[:, 0, 0], dd.min(-1).values,
        (perto[:, 0] + perto[:, 1] + perto[:, 2] + perto[:, 3]) * 0.25,
        (lt[:, 1, 0] + lt[:, 2, 0] + lt[:, 3, 0] + lt[:, 4, 0]) * 0.25, ld.min(-1).values,
    ]
    return torch.stack(s, -1)


class MemoriaLote:
    """O estado da memória de um time em cada partida do lote: [E, escalas, sinais] e o nº de passos vistos."""

    def __init__(self, E: int, device):
        import torch
        self.alfa = torch.tensor(alfas_np(), device=device)
        self.m = torch.zeros((E, len(MEIAS_VIDAS), N_SINAIS), device=device)
        self.n = torch.zeros(E, device=device)

    def reinicia(self, mascara):
        """Zera as partidas da máscara (bool [E]): partida nova."""
        import torch
        self.m = torch.where(mascara[:, None, None], torch.zeros_like(self.m), self.m)
        self.n = torch.where(mascara, torch.zeros_like(self.n), self.n)

    def atualiza(self, raw, c: int, so=None):
        """Mais um passo, com os sinais da coluna `c` do raw; `so` (bool [E]) limita às partidas marcadas."""
        import torch
        s = sinais_torch(raw, c)
        n1 = self.n + 1.0
        a = torch.maximum(self.alfa[None, :], 1.0 / n1[:, None])
        m = self.m + a[:, :, None] * (s[:, None, :] - self.m)
        if so is None:
            self.m, self.n = m, n1
        else:
            self.m = torch.where(so[:, None, None], m, self.m)
            self.n = torch.where(so, n1, self.n)

    def vetor(self):
        """[E, DIM_MEM], escala a escala (a mesma ordem do agent.py)."""
        return self.m.reshape(self.m.shape[0], -1)


def junta(f, mem):
    """Observação [E, A, D] + memória do time [E, M] (a mesma para os A jogadores) -> [E, A, D + M]."""
    import torch
    return torch.cat([f, mem[:, None, :].expand(-1, f.shape[1], -1)], -1)
