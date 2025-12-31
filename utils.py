# neste arquivo eu faço a normalização dos dados

import torch


def normalizar_dados(dados):
    dados_norm = dados.clone()
    # escolhendo valores máximos para normalização
    dados_norm[:, 0] = dados[:, 0] / 20000   # renda
    dados_norm[:, 1] = dados[:, 1] / 5       # dependentes
    dados_norm[:, 2] = dados[:, 2] / 5000    # parcela
    return dados_norm


# def criar_feature_C(dados):
 #   # criando C como feature
  #  C = (dados[:, 0] - dados[:, 2]) / dados[:, 1]
   # C = C.unsqueeze(1)  # transformando em coluna
    # dados_com_C = torch.cat((dados, C), dim=1)

   # return dados_com_C


def normalizar_dados_V2(dados):

    dados_norm_V2 = dados.clone()
    # escolhendo valores máximos para normalização
    dados_norm_V2[:, 0] = dados[:, 0] / 20000   # renda
    dados_norm_V2[:, 1] = dados[:, 1] / 5       # dependentes
    dados_norm_V2[:, 2] = dados[:, 2] / 5000    # parcela

    dados_norm_V2[:, 3] = dados[:, 3]

    return dados_norm_V2
