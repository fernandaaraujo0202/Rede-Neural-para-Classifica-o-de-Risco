# aqui vou gerar 5000 dados aleatórios para simular o dataset
import torch
import random

N = 5000    # número de amostras

dados = []
risco = []

for _ in range(N):
    R = random.uniform(1000, 25000)  # renda
    D = random.randint(1, 5)  # dependentes
    V = random.uniform(500, 5000)  # parcela

    C = (R - V)/D

    if C < 1500:
        classe = 0
    elif C <= 4500:
        classe = 1
    else:
        classe = 2

    dados.append([R, D, V])
    risco.append(classe)
dados = torch.tensor(dados, dtype=torch.float32)
risco = torch.tensor(risco, dtype=torch.long)

print("dada.risco:", risco.tolist())
