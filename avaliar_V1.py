import model_V1 as modelo
import utils
from evaluate import avaliar_modelo

acc = avaliar_modelo(modelo, utils.normalizar_dados)


print("Acurácia do modelo V1:", acc)
