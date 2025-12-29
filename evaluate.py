import torch
import data
import model
from rule_based import regra_fixa
import utils

x = utils.normalizar_dados(data.dados)
y = data.risco


model.model.eval()

with torch.no_grad():
    # dados de validação
    dados_val = (torch.tensor([
        [3100.0, 2.0, 1300.0],   # c = 900   -> 0
        [7800.0, 3.0, 2500.0],   # c = 1766  -> 1
        [16000.0, 2.0, 2000.0],  # c = 7000  -> 2

        [2700.0, 1.0, 1300.0],   # c = 1400  -> 0
        [9200.0, 4.0, 3200.0],   # c = 1500  -> 1
        [21000.0, 3.0, 2000.0],  # c = 6333  -> 2

        [3400.0, 2.0, 900.0],    # c = 1250  -> 0
        [8600.0, 2.0, 2000.0],   # c = 3300  -> 1
        [18000.0, 4.0, 2000.0],  # c = 4000  -> 2

        [2900.0, 1.0, 1500.0],   # c = 1400  -> 0
        [10500.0, 3.0, 3000.0],  # c = 2500  -> 1
        [24000.0, 4.0, 2000.0],  # c = 5500  -> 2

        [3600.0, 2.0, 1200.0],   # c = 1200  -> 0
        [9900.0, 2.0, 2500.0],   # c = 3700  -> 1
        [15000.0, 2.0, 1000.0],  # c = 7000  -> 2
    ]))

    dados_val_norm = utils.normalizar_dados(dados_val)

    resultados = model.model(dados_val_norm)

    classe = torch.argmax(resultados, dim=1)
    regra = regra_fixa(dados_val)

    acertos = (classe == regra).sum().item()

    print("Classes regra fixa:", regra.tolist())
    print("Classes previstas:", classe.tolist())
    print(
        f"Acurácia treino: {acertos}/{regra.size(0)} = {acertos/regra.size(0):.2%}")
