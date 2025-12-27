import torch
from torch.utils.data import TensorDataset, DataLoader
import model
import data

model.model.train()

# organizar os dados

dataset = TensorDataset(data.dados_norm, data.risco)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=12, shuffle=True)

for epoch in range(5000):
    for xdados, yrisco in dataloader:

        y = model.model(xdados)

        loss = model.loss_fn(y, yrisco)

        # Zerar os gradientes
        model.optimizer.zero_grad()

        # Backward pass e otimização
        loss.backward()

        model.optimizer.step()

    if (epoch+1) % 1000 == 0:
        print(f'Epoch [{epoch+1}/5000], Loss: {loss.item():.2f}')
