import data
import utils
import torch
import torch.optim as optim
import model_V2
from torch.utils.data import TensorDataset, DataLoader

model_V2.model.train()

# criando dados com C

dados_brutos = data.dados

R = dados_brutos[:, 0]
D = dados_brutos[:, 1]
V = dados_brutos[:, 2]

C = ((R - V) / D).unsqueeze(1)

dados_com_C = torch.cat((dados_brutos, C), dim=1)

x_norm = utils.normalizar_dados_V2(dados_com_C)

y = data.risco


# preparando os dados

dataset = TensorDataset(x_norm, y)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True,)

# treinando o modelo

for epoch in range(1000):
    for xb, yb in dataloader:
        ytarget = model_V2.model(xb)
        loss = model_V2.loss_fn_V2(ytarget, yb)

        model_V2.optimizer_V2.zero_grad()
        loss.backward()
        model_V2.optimizer_V2.step()

    if (epoch+1) % 100 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.3f}')
