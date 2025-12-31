
import torch
import torch.nn as nn
import torch.optim as optim


model = nn.Sequential(
    # Camada de entrada com 4 features (adicionando C)
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16, 3),
)

optimizer_V2 = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn_V2 = nn.CrossEntropyLoss(weight=torch.tensor([3, 1.5, 1]))
