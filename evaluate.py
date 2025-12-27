import torch
import torch.nn as nn
import model


model.model.eval()

with torch.no_grad():
    # dados de validação
    dados_val = torch.tensor([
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
    ])

    # normalizar os dados para ele não achar que algum feauture é mais importante que outro
    val_norm = dados_val.clone()

    # escolhendo valores máximos para normalização
    val_norm[:, 0] = dados_val[:, 0] / 20000   # renda
    val_norm[:, 1] = dados_val[:, 1] / 5       # dependentes
    val_norm[:, 2] = dados_val[:, 2] / 5000    # parcela

    resultados = model.model(val_norm)

    classe = torch.argmax(resultados, dim=1)
    print("Classes previstas:", classe.tolist())
