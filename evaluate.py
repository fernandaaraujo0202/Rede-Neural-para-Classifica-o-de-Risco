import torch
import data
import model
from rule_based import regra_fixa
import utils
import random

x = utils.normalizar_dados(data.dados)
y = data.risco


model.model.eval()

with torch.no_grad():

    dados_val = []

    for _ in range(1000):
        R = random.uniform(1000, 25000)  # renda
        D = random.randint(1, 5)  # dependentes
        V = random.uniform(500, 5000)  # parcela

        dados_val.append([R, D, V])

    dados_val = torch.tensor(dados_val, dtype=torch.float32)

# dados de validação
    dados_val_norm = utils.normalizar_dados(dados_val)

    resultados = model.model(dados_val_norm)

    classe = torch.argmax(resultados, dim=1)
    regra = regra_fixa(dados_val)

    acertos = (classe == regra).sum().item()

    print("Classes regra fixa:", regra.tolist())
    print("Classes previstas:", classe.tolist())
    print(
        f"Acurácia treino: {acertos}/{regra.size(0)} = {acertos/regra.size(0):.2%}")
