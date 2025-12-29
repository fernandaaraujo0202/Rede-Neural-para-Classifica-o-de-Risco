import torch
import random
import model_V1 as model
import utils
from rule_based import regra_fixa


def gerar_teste(n=1000):
    dados = []
    for _ in range(n):
        R = random.uniform(1000, 25000)
        D = random.randint(1, 5)
        V = random.uniform(500, 5000)
        dados.append([R, D, V])
    return torch.tensor(dados, dtype=torch.float32)


dados_test = gerar_teste(1000)

dados_test_norm = utils.normalizar_dados(dados_test)

pred_modelo = torch.argmax(model.model(dados_test_norm), dim=1)
pred_regra = regra_fixa(dados_test)

acc = (pred_modelo == pred_regra).float().mean()

print(f"Acurácia real: {acc:.2%}")
