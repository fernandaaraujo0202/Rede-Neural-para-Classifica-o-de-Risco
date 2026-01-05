import torch
import random
from rule_based import regra_fixa


def gerar_teste():
    dados = []
    for _ in range(1000):
        R = random.uniform(1000, 25000)
        D = random.randint(1, 5)
        V = random.uniform(500, 5000)

        dados.append([R, D, V])
    return torch.tensor(dados, dtype=torch.float32)


def dimensao_entrada(modelo):
    for layer in modelo.model.modules():
        if isinstance(layer, torch.nn.Linear):
            return layer.in_features
    raise ValueError(
        "Não foi possível determinar a dimensão de entrada do modelo.")


def avaliar_modelo(modelo, n=1000):
    modelo.model.eval()

    dados_test = gerar_teste()  # pegando dados de teste
    # normalizando os dados de teste

    with torch.no_grad():
        y_target_teste = modelo.model(dados_test)  # previsões do modelo
        pred_modelo = torch.argmax(y_target_teste, dim=1)

    # essa recebe apenas R, D, V (sem normalização)
    pred_regra = regra_fixa(dados_test[:, :3])

    acc = (pred_modelo == pred_regra).float().mean()  # ACURÁCIA

    print(f"Acurácia real: {acc:.2%}")
