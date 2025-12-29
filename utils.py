# neste arquivo eu faço a normalização dos dados

def normalizar_dados(dados):
    dados_norm = dados.clone()
    # escolhendo valores máximos para normalização
    dados_norm[:, 0] = dados[:, 0] / 20000   # renda
    dados_norm[:, 1] = dados[:, 1] / 5       # dependentes
    dados_norm[:, 2] = dados[:, 2] / 5000    # parcela
    return dados_norm
