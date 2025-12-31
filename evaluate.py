import torch
import random
from rule_based import regra_fixa


def gerar_teste(n=1000, c=False):
    dados = []
    for _ in range(n):
        R = random.uniform(1000, 25000)
        D = random.randint(1, 5)
        V = random.uniform(500, 5000)

        if c:
            C = (R - V) / D
            dados.append([R, D, V, C])
        else:
            dados.append([R, D, V])
    return torch.tensor(dados, dtype=torch.float32)


def dimensao_entrada(modelo):
    for layer in modelo.model.modules():
        if isinstance(layer, torch.nn.Linear):
            return layer.in_features
    raise ValueError(
        "Não foi possível determinar a dimensão de entrada do modelo.")


def avaliar_modelo(modelo, normalizador, n=1000):
    modelo.model.eval()

    dim_entrada = dimensao_entrada(modelo)
    c = dim_entrada == 4

    dados_test = gerar_teste(n, c=c)  # pegando dados de teste
    # normalizando os dados de teste
    dados_test_norm = normalizador(dados_test)

    with torch.no_grad():
        y_target_teste = modelo.model(dados_test_norm)  # previsões do modelo
        pred_modelo = torch.argmax(y_target_teste, dim=1)

    # essa recebe apenas R, D, V (sem normalização)
    pred_regra = regra_fixa(dados_test[:, :3])

    acc = (pred_modelo == pred_regra).float().mean()  # ACURÁCIA

    print(f"Acurácia real: {acc:.2%}")
