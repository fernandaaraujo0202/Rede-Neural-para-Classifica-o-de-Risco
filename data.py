# aqui os tensores 'dados' e 'risco' armazena os dados para treino.

import torch
import torch.nn

# Dados de exemplo (Renda mensal (R), Quantidade de dependentes da renda (Q), Valor da parcela (V) em reais)

# Tensor de entradas: [R, Q, V]

dados = torch.tensor([
    [3000.0, 2.0, 1200.0],   # c = 900   -> classe 0
    [7000.0, 2.0, 2000.0],   # c = 2500  -> classe 1
    [12000.0, 2.0, 2000.0],  # c = 5000  -> classe 2

    [2800.0, 1.0, 1500.0],   # c = 1300  -> classe 0
    [8000.0, 2.0, 3000.0],   # c = 2500  -> classe 1
    [15000.0, 3.0, 1500.0],  # c = 4500  -> classe 2

    [3500.0, 2.0, 1000.0],   # c = 1250  -> classe 0
    [9000.0, 3.0, 3000.0],   # c = 2000  -> classe 1
    [20000.0, 4.0, 2000.0],  # c = 4500  -> classe 2

    [2600.0, 1.0, 1200.0],   # c = 1400  -> classe 0
    [10000.0, 4.0, 4000.0],  # c = 1500  -> classe 1
    [18000.0, 2.0, 2000.0],  # c = 8000  -> classe 2

    [4000.0, 2.0, 1200.0],   # c = 1400  -> classe 0
    [8500.0, 2.0, 2000.0],   # c = 3250  -> classe 1
    [14000.0, 2.0, 2000.0],  # c = 6000  -> classe 2

    [3200.0, 2.0, 800.0],    # c = 1200  -> classe 0
    [7500.0, 3.0, 2000.0],   # c = 1833  -> classe 1
    [16000.0, 3.0, 2000.0],  # c = 4666  -> classe 2

    [2900.0, 1.0, 1500.0],   # c = 1400  -> classe 0
    [11000.0, 4.0, 4000.0],  # c = 1750  -> classe 1
    [22000.0, 4.0, 2000.0],  # c = 5000  -> classe 2

    [3600.0, 2.0, 1000.0],   # c = 1300  -> classe 0
    [9500.0, 2.0, 2000.0],   # c = 3750  -> classe 1
    [17000.0, 2.0, 2000.0],  # c = 7500  -> classe 2

    [3300.0, 2.0, 900.0],    # c = 1200  -> classe 0
    [8800.0, 3.0, 2500.0],   # c = 2100  -> classe 1
    [19000.0, 3.0, 2000.0],  # c = 5666  -> classe 2

    [3100.0, 2.0, 1300.0],   # c = 900   -> classe 0
    [7800.0, 3.0, 2500.0],   # c = 1766  -> classe 1
    [16000.0, 2.0, 2000.0],  # c = 7000  -> classe 2
])

# Tensor de saída (classes)
risco = torch.tensor([
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2,
    0, 1, 2
])


# normalizar os dados para ele não achar que algum feauture é mais importante que outro
dados_norm = dados.clone()

# escolhendo valores máximos para normalização
dados_norm[:, 0] = dados[:, 0] / 20000   # renda
dados_norm[:, 1] = dados[:, 1] / 5       # dependentes
dados_norm[:, 2] = dados[:, 2] / 5000    # parcela
