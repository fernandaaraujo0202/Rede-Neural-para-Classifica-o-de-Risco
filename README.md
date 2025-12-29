Classificando o risco de se endividar ao comparar um apartamento

Esse é um projeto que simula a classificaçãode riscos de uma pessoa se endividar ao comprar um apartamento. 

Para isso, os dados de entradas devem ser:

- Renda mensal
- Quantidade de dependentes da renda
- Valor da parcela

Os dados de saída são:

- Risco baixo
- Risco médio
- Risco alto

Os rótulos foram gerados a partir de uma regra financeira simplificada, utilizada apenas para criar o conjunto de treinamento. O modelo não tem acesso a essa regra, aprendendo o padrão apenas a partir dos exemplos fornecidos.

Para os dados de treino:  C = (R-V)/D
Classe 0: C < 1500
Classe 1: 1500 <= C <= 4500
Classe 2: C > 4500

V1.0 - Devido a não-linearidade da regra, encontrei dificuldade para obter exito nas aproximações. Foi preciso aumentar os dados e as repetições do treino, além de diminuir o lr. 

V2.0 - Na versão 2.0 foi introduzido a feature "C" nos dados, para que ele aprenda os limites.


