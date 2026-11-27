# média dos pesos (model soup) de checkpoints que partiram do mesmo init; buffers inteiros vêm do 1º
import sys, torch
saida, entradas = sys.argv[1], sys.argv[2:]
cks = [torch.load(c, map_location="cpu", weights_only=False) for c in entradas]
assert all(c["rede"] == cks[0]["rede"] for c in cks), "arquiteturas diferentes"
pesos = {}
for k, v in cks[0]["pesos"].items():
    if v.is_floating_point():
        pesos[k] = sum(c["pesos"][k] for c in cks) / len(cks)
    else:
        assert all(torch.equal(c["pesos"][k], v) for c in cks) or k.endswith("n") or "cont" in k, k
        pesos[k] = v.clone()
torch.save({"rede": cks[0]["rede"], "pesos": pesos, "cfg": cks[0].get("cfg"), "passos": 0, "sopa_de": entradas}, saida)
print("sopa", saida, "de", len(cks), "| chaves:", len(pesos), "| não-float:", [k for k,v in pesos.items() if not v.is_floating_point()])
