"""
Valores padrão compartilhados entre flappy.py e iniciar_algoritmo.py.

Este arquivo não importa gymnasium/pygame/matplotlib, para que a tela inicial
abra rápido. Cada campo vira um argumento de linha de comando do flappy.py
(ex.: epsilon_decay -> --epsilon-decay).
"""

from dataclasses import dataclass


@dataclass
class Parametros:
    """Hiperparâmetros do Q-learning."""
    alpha: float = 0.2                 # taxa de aprendizado
    gamma: float = 0.95                # fator de desconto
    epsilon: float = 0.1               # exploração inicial
    epsilon_decay: float = 0.999       # decaimento de epsilon por episódio
    epsilon_min: float = 0.0
    prob_flap_exploracao: float = 0.1  # na exploração, bater asas só 10% das vezes
                                       # (50% faria o pássaro bater no teto o tempo todo)
    recompensa_morte: float = -10.0    # substitui o -1 padrão do ambiente: punição mais forte
    limite_pontos: int = 300           # encerra o episódio de treino ao passar N canos


@dataclass
class Execucao:
    """Como o treino é executado e exibido."""
    episodios: int = 1000
    mostrar_cada: int = 100            # exibir 1 episódio de treino a cada N (0 = nunca)
    fps: int = 60                      # velocidade das partidas exibidas
    partidas: int = 3                  # partidas de demonstração ao final
    intervalo_graficos: float = 0.3    # tempo mínimo (s) entre redesenhos de cada janela
