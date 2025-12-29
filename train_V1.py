import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import model_V1 as model
import data
import utils

model.model.train()

x = utils.normalizar_dados(data.dados)
y = data.risco

# organizar os dados

dataset = TensorDataset(x, y)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

for epoch in range(10000):
    for xdados, yrisco in dataloader:

        y = model.model(xdados)

        loss = model.loss_fn(y, yrisco)

        # Zerar os gradientes
        model.optimizer.zero_grad()

        # Backward pass e otimização
        loss.backward()

        model.optimizer.step()

    if (epoch+1) % 1000 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.3f}')
