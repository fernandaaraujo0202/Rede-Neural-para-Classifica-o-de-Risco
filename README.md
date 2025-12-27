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

O modelo aprende...

Para os dados de treino:  C = (R-V)/D
Classe 0: C < 1500
Classe 1: 1500 <= C <= 4500
Classe 2: C > 4500


Os parâmetros aqui utilizados são limitados e a lógica dos cálculos para essa conclusão não se aplica na vida real. Para a versão 2.0 vale colocar novos parâmetros, que também influenciam nessa análise e acrescentar mais camadas ocultas.