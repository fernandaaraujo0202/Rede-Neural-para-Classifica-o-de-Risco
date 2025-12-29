# Definindo o modelo da rede neural
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Sequential(
    # Camada de entrada com 3 features + oculta com 16 neurônios
    nn.Linear(3, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 3),  # Camada de saída com as 3 classes
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
loss_fn = nn.CrossEntropyLoss()
