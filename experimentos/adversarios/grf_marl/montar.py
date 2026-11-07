"""Monta os adversários do GRF_MARL como pastas de submissão da arena (teams/grf_<nome>/).

    python experimentos/adversarios/grf_marl/montar.py            # os 9 modelos 5 contra 5
    python experimentos/adversarios/grf_marl/montar.py GKBug_v0   # só alguns

Baixa o actor.pt de cada modelo de github.com/jidiai/GRF_MARL (commit fixo) e tira os pesos SEM
executar o pickle: um unpickler restrito troca toda classe por um stub e só monta tensores (o actor.pt
deles é um torch.save do nn.Module inteiro, que o torch.load comum executaria). Os pesos e as pastas
ficam em teams/, fora do git.
"""
import collections
import os
import pickle
import shutil
import sys
import urllib.request
import zipfile

import numpy as np
import torch

COMMIT = "6cf67a509dc204f5f413adaa57619652580c80f1"   # main de 19/05/2024
URL = f"https://raw.githubusercontent.com/jidiai/GRF_MARL/{COMMIT}/light_malib/trained_models/gr_football/5_vs_5"
MODELOS = ["3-1_LongPass", "3-1_formation", "GKBug_v0", "GKBug_v1", "GKBug_v2", "GKBug_v3",
           "PassingMain_v1", "PassingMain_v2", "defense_v3"]
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "..", ".."))


class _Stub:
    def __init__(self, *a, **k):
        self._state = None

    def __setstate__(self, st):
        self._state = st


def _tensor(storage, offset, size, stride, *resto):
    return torch.as_strided(storage, size, stride, offset)


def tensores(caminho):
    """{nome do parâmetro: np.ndarray} de um torch.save de nn.Module, sem executar código do arquivo."""
    z = zipfile.ZipFile(caminho)
    raiz = z.namelist()[0].split("/")[0]
    tipos = {"FloatStorage": torch.float32, "DoubleStorage": torch.float64, "LongStorage": torch.int64,
             "IntStorage": torch.int32, "BoolStorage": torch.bool}

    class Restrito(pickle.Unpickler):
        def find_class(self, mod, nome):
            if mod == "torch._utils" and nome in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _tensor
            if mod == "torch._utils" and nome == "_rebuild_parameter":
                return lambda dado, *r: dado
            if mod == "collections" and nome == "OrderedDict":
                return collections.OrderedDict
            if mod == "torch" and nome.endswith("Storage"):
                return nome
            return _Stub

        def persistent_load(self, pid):
            _, tipo, chave, _loc, _n = pid
            dado = z.read(f"{raiz}/data/{chave}")
            return torch.frombuffer(bytearray(dado), dtype=tipos[tipo])

    modulo = Restrito(z.open(f"{raiz}/data.pkl")).load()
    saida = {}

    def andar(o, pref):
        st = getattr(o, "_state", None)
        if not isinstance(st, dict):
            return
        for k, v in st.get("_parameters", {}).items():
            if v is not None:
                saida[pref + k] = v.clone().numpy()
        for k, v in st.get("_modules", {}).items():
            andar(v, pref + k + ".")
        if "_use_rnn" in st and st["_use_rnn"]:
            raise ValueError("modelo com RNN: não suportado")

    andar(modulo, "")
    return saida


def montar(nome):
    cache = os.path.join(RAIZ, "teams", "_grf_marl_baixados", nome)
    os.makedirs(cache, exist_ok=True)
    ator = os.path.join(cache, "actor.pt")
    if not os.path.exists(ator):
        urllib.request.urlretrieve(f"{URL}/{nome}/actor.pt", ator)
    t = tensores(ator)
    p = {}
    if "base._feature_norm.layer.weight" in t:          # PartialLayernorm (133 + 59): enhanced_LightActionMask_5
        p.update(codificador="enhanced5", n_ln=2,
                 ln0_w=t["base._feature_norm.layer.weight"], ln0_b=t["base._feature_norm.layer.bias"],
                 ln1_w=t["base._feature_norm.layer2.weight"], ln1_b=t["base._feature_norm.layer2.bias"])
    else:                                               # LayerNorm(133): encoder_basic com num_players=10
        p.update(codificador="basic", n_ln=1,
                 ln0_w=t["base._feature_norm.weight"], ln0_b=t["base._feature_norm.bias"])
    idx = sorted(int(k.split(".")[2]) for k in t if k.startswith("base.net.") and k.endswith(".weight"))
    for i, j in enumerate(idx):
        p[f"W{i}"] = t[f"base.net.{j}.weight"]
        p[f"b{i}"] = t[f"base.net.{j}.bias"]
    p.update(n_camadas=len(idx), Wout=t["out.weight"], bout=t["out.bias"])
    entrada = p["W0"].shape[1]
    assert entrada == (192 if p["codificador"] == "enhanced5" else 133), (nome, entrada)

    pasta = os.path.join(RAIZ, "teams", f"grf_{nome}")
    shutil.rmtree(pasta, ignore_errors=True)
    os.makedirs(os.path.join(pasta, "weights"))
    np.savez(os.path.join(pasta, "weights", "politica.npz"), **p)
    shutil.copy(os.path.join(AQUI, "agent_grf.py"), os.path.join(pasta, "agent.py"))
    camadas = "-".join(str(p[f"W{i}"].shape[0]) for i in range(len(idx)))
    with open(os.path.join(pasta, "manifest.yml"), "w", encoding="utf-8") as f:
        f.write(f"team: grf_{nome}\nmembers: []\ncontrolled_players: 4\ndeterministic: true\n"
                f"description: >\n  GRF_MARL 5_vs_5 pré-treinado ({nome}, commit {COMMIT[:7]}), "
                f"MLP {camadas} ReLU, codificador {p['codificador']}.\n")
    print(f"teams/grf_{nome}: codificador {p['codificador']} ({entrada} entradas), MLP {camadas}")


if __name__ == "__main__":
    for nome in sys.argv[1:] or MODELOS:
        montar(nome)
