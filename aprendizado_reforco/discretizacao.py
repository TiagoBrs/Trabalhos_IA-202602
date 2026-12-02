"""
Discretização do estado do Flappy Bird (usada pelo agente e pelos gráficos).

O FlappyBird-v0 (use_lidar=False) devolve 12 valores contínuos e normalizados:
  [0:9]  3 canos x (posição x, y do fim do cano de cima, y do início do cano de baixo)
  [9]    posição y do pássaro   [10] velocidade vertical   [11] rotação
A tabela Q precisa de estados discretos, então usamos 3 variáveis divididas em faixas (bins).
"""

import numpy as np

PLAYER_X = 57 / 288      # posição x fixa do pássaro (normalizada pela largura da tela)
PIPE_W = 52 / 288        # largura do cano
PLAYER_H = 24 / 512      # altura do pássaro

BINS_DX = np.linspace(-0.2, 0.8, 11)   # distância horizontal até o próximo cano
BINS_DY = np.linspace(-0.4, 0.4, 17)   # centro da abertura - centro do pássaro
BINS_VY = np.linspace(-0.9, 1.0, 8)    # velocidade vertical (negativa = subindo)

# np.digitize com k limites gera k+1 faixas
N_DX, N_DY, N_VY = len(BINS_DX) + 1, len(BINS_DY) + 1, len(BINS_VY) + 1   # 12, 18, 9
N_ESTADOS = N_DX * N_DY * N_VY                                             # 1944
N_ACOES = 2  # 0 = não fazer nada, 1 = bater asas


def discretizar(obs):
    """Converte a observação contínua em um índice (dx, dy, vy) da tabela Q."""
    canos = obs[:9].reshape(3, 3)
    # próximo cano = o primeiro cuja borda direita ainda está à frente do pássaro
    proximo = next((c for c in canos if c[0] + PIPE_W > PLAYER_X), canos[-1])
    dx = proximo[0] - PLAYER_X
    centro_abertura = (proximo[1] + proximo[2]) / 2
    dy = centro_abertura - (obs[9] + PLAYER_H / 2)  # > 0: pássaro acima da abertura
    vy = obs[10]
    return (int(np.digitize(dx, BINS_DX)),
            int(np.digitize(dy, BINS_DY)),
            int(np.digitize(vy, BINS_VY)))


def descricao_velocidade(vy):
    if vy == 0:
        return "subindo rápido"
    if vy == N_VY - 1:
        return "caindo rápido"
    return f"vel. {BINS_VY[vy - 1]:+.2f} a {BINS_VY[vy]:+.2f}"
