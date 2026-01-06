Classificando o risco de se endividar ao comparar um apartamento

Esse é um projeto que simula a classificaçãode riscos de uma pessoa se endividar ao fazer uma compra em parcelas no valor entre 1000 e 5000 reais. 

Para isso, os dados de entradas devem ser:

- Renda mensal (R)
- Quantidade de dependentes da renda (D)
- Valor da parcela (V)

Os dados de saída são:

- Risco baixo (0)
- Risco médio (1)
- Risco alto (2)

Os rótulos foram gerados a partir de uma regra financeira simplificada, utilizada apenas para criar o conjunto de treinamento. O modelo não tem acesso a essa regra, aprendendo o padrão apenas a partir dos exemplos fornecidos.

Para os dados de treino:  C = R - 2 * V - 800 * D
Classe 0: C < 2000
Classe 1: 2000 <= C <= 4500
Classe 2: C > 4500


Para a versão 2...
