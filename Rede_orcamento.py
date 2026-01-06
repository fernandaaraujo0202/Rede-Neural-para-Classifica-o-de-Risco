import torch
import torch.nn as nn
import random
from torch.utils.data import DataLoader, TensorDataset
# *************************************************
# dados para treino (tem target)
# *************************************************


def gerar_dados():
    conjunto_dados = []
    conjunto_target = []

    for i in range(1000):
        R = random.uniform(1000, 20000)  # renda
        V = random.uniform(1000, 5000)  # valor
        D = random.randint(0, 3)  # dependentes

        # é um dado que entra no neurônio
        x = [R/20000, V/5000, D/3]

        conjunto_dados.append(x)

        C = R - 2*V - 800 * D

        if C < 2000:
            classe = 0
        elif 2000 <= C <= 4500:
            classe = 1
        else:
            classe = 2

        # resultado: conjunto_dados e conjunto_target são listas
        conjunto_target.append(classe)

    # transforma em tensor esses conjuntos de dados
    conjunto_dados = torch.tensor(conjunto_dados, dtype=torch.float32)
    conjunto_target = torch.tensor(conjunto_target, dtype=torch.long)

    # *************************************************
    #  Manipulação dos dados
    # *************************************************

    # definindo dados que serão maninulados na avaliação
    # print(dataset[0]) mostra o primeiro conjunto de dados

    dataset = TensorDataset(conjunto_dados, conjunto_target)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=2, shuffle=True)
    # resultado:  conjunto_dados é uma matriz e cada linha é um [R,V,D]  e conjunto_target é uma matriz linha com as classes
    return dataloader


# *******************************************************
#  Definindo Rede Neural Artificial a partir da classe nn.
# *******************************************************


class orcamento(nn.Module):
    def __init__(self):

        super(orcamento, self).__init__()  # inicializa a classe 'pai'

        self.linear_relu = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )

    # definindo como será feito o backpropagation
    def forward(self, dados):
        output = self.linear_relu(dados)
        return output


# preparando a rede para o dispositivo que vai processar
model = orcamento()

# *************************************************
#  Otimizador e Loss
# *************************************************

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# *************************************************
# Função que treina a rede
# *************************************************


def train(dataloader, model, optimizer, loss_fn):
    model.train()
    for x, y in dataloader:

        predicao = model(x)  # faz previsão
        loss = loss_fn(predicao, y)  # compara com o valor de y

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()  # recalcula todos os pesos
    return (loss)

# *************************************************
# Função de validação
# *************************************************


def validation(dataloader, model, loss_fn):

    size = len(dataloader.dataset)  # total de dados para validar
    num_batches = len(dataloader)

    model.eval()

    loss_val, correct = 0, 0

    with torch.no_grad():
        for x, y in dataloader:
            predicao_val = model(x)
            loss_val += loss_fn(predicao_val, y).item()
            correct += (predicao_val.argmax(1) ==
                        y).type(torch.float).sum().item()
    loss_val /= num_batches
    correct /= size
    return loss_val, correct  # Retorna os valores para monitoramento

# *************************************************
# Treinando a rede
# *************************************************


dataloader = gerar_dados()

for epoch in range(100):

    loss = train(dataloader, model, optimizer, loss_fn)

    if epoch % 10 == 0:
        print(f"epoch: {epoch}| Loss: {loss} ")


# *******************************************
# Testando com dados nunca vistos
# ********************************************


for i in range(5):

    dataloader = gerar_dados()

    loss_v, acc = validation(dataloader, model, loss_fn)

    print(f"Época {i}: Perda = {loss_v:.4f} | Acurácia = {acc*100:>5.1f}%")
