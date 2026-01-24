# Classificador de Risco - Projeto de Estudo

![Status do Projeto](https://img.shields.io/badge/status-concluído-green)

Este repositório é um espaço dedicado ao **estudo e prática** de Python, automação web e inteligência artificial. 
Aqui eu uso PyTorch e treino um modelo de rede neural para aprender padrões baseados em 3 variáveis:

* **Renda mensal (R)**
* **Quantidade de dependentes (D)**
* **Valor da parcela (V)**

**Regra de Negócio para Treinamento:**

Para gerar os rótulos (labels) de treino, usei uma métrica de capacidade financeira ($C$):

$$C = R - (2 \times V) - (800 \times D)$$

| Capacidade ($C$)| Classe de Risco | Descrição |
| :--- | :--- | :--- |
| $C < 2000$ | **0 (Baixo)** | Baixa probabilidade de comprometimento. |
| $2000 \le C \le 4500$ | **1 (Médio)** | Alerta moderado sobre a renda. |
| $C > 4500$ | **2 (Alto)** | Alto comprometimento da renda mensal. |

> **Nota de estudo:** O modelo de IA não tem acesso à fórmula acima. Ele busca induzir essa lógica apenas observando os exemplos do conjunto de dados.

---

## Como rodar

```
python Rede_orcamento.py
```
