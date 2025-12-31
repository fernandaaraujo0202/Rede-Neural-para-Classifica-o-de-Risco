import model_V2 as modelo
import utils
from evaluate import avaliar_modelo
import data


acc = avaliar_modelo(modelo, utils.normalizar_dados_V2)

print("Acurácia do modelo V2:", acc)
