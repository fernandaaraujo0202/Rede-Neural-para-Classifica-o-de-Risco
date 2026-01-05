import torch


def regra_fixa(x):
    R, D, V = x[:, 0], x[:, 1], x[:, 2]

    C = R - (2 * V + 1000 * D)

    classes = torch.zeros(len(C), dtype=torch.long)
    classes[C >= 1500] = 1
    classes[C > 4500] = 2

    return classes
