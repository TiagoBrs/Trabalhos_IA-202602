"""
Q-learning tabular para Flappy Bird (Gymnasium + flappy-bird-gymnasium).

Dependências:
    pip install gymnasium flappy-bird-gymnasium numpy matplotlib

Uso:
    python flappy_qlearning.py                 # treina e depois mostra o agente jogando
    python flappy_qlearning.py --episodios 8000
    python flappy_qlearning.py --carregar      # pula o treino e usa qtable_flappy.npy
    python flappy_qlearning.py --sem-graficos  # treino mais rápido, sem a janela do matplotlib
"""

import argparse
import time

import flappy_bird_gymnasium  # noqa: F401  (o import registra o ambiente "FlappyBird-v0")
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------
# Hiperparâmetros do Q-learning
# ----------------------------------------------------------------------------
ALPHA = 0.2             # taxa de aprendizado
GAMMA = 0.95            # fator de desconto
EPSILON = 0.1           # exploração inicial
EPSILON_DECAY = 0.999   # decaimento por episódio
EPSILON_MIN = 0.0
PROB_FLAP_EXPLORACAO = 0.1  # na exploração, bater asas só 10% das vezes
                            # (50% faria o pássaro bater no teto o tempo todo)
RECOMPENSA_MORTE = -10.0    # substitui o -1 padrão do ambiente: punição mais forte
LIMITE_PONTOS_TREINO = 100  # encerra o episódio de treino ao passar N canos
ARQUIVO_QTABLE = "qtable_flappy.npy"

# ----------------------------------------------------------------------------
# Discretização do estado
# ----------------------------------------------------------------------------
# O FlappyBird-v0 (use_lidar=False) devolve 12 valores contínuos e normalizados:
#   [0:9]  3 canos x (posição x, y do fim do cano de cima, y do início do cano de baixo)
#   [9]    posição y do pássaro   [10] velocidade vertical   [11] rotação
# A tabela Q precisa de estados discretos, então usamos 3 variáveis divididas em faixas (bins).
PLAYER_X = 57 / 288      # posição x fixa do pássaro (normalizada pela largura da tela)
PIPE_W = 52 / 288        # largura do cano
PLAYER_H = 24 / 512      # altura do pássaro

BINS_DX = np.linspace(-0.2, 0.8, 11)   # distância horizontal até o próximo cano
BINS_DY = np.linspace(-0.4, 0.4, 17)   # centro da abertura - centro do pássaro
BINS_VY = np.linspace(-0.9, 1.0, 8)    # velocidade vertical (negativa = subindo)

N_DX, N_DY, N_VY = len(BINS_DX) + 1, len(BINS_DY) + 1, len(BINS_VY) + 1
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


# ----------------------------------------------------------------------------
# Visualização da tabela Q com matplotlib
# ----------------------------------------------------------------------------
class Painel:
    """Janela com 3 gráficos: valor dos estados, política aprendida e curva de pontos."""

    def __init__(self):
        plt.ion()
        self.fig, (self.ax_v, self.ax_pol, self.ax_curva) = plt.subplots(1, 3, figsize=(15, 4.8))
        self.fig.canvas.manager.set_window_title("Q-learning - Flappy Bird")
        vazio = np.full((N_DY, N_DX), np.nan)
        ext = (BINS_DX[0], BINS_DX[-1], BINS_DY[0], BINS_DY[-1])
        kw = dict(origin="lower", aspect="auto", extent=ext)

        self.img_v = self.ax_v.imshow(vazio, cmap="viridis", **kw)
        self.fig.colorbar(self.img_v, ax=self.ax_v, label="max Q(s, a)")
        self.img_pol = self.ax_pol.imshow(vazio, cmap="coolwarm", vmin=0, vmax=1, **kw)
        cb = self.fig.colorbar(self.img_pol, ax=self.ax_pol, ticks=[0, 1])
        cb.ax.set_yticklabels(["nada", "bater asas"])
        for ax in (self.ax_v, self.ax_pol):
            ax.set_xlabel("distância horizontal até o cano")
            ax.set_ylabel("pássaro acima (+) / abaixo (−) da abertura")
        self.marca = self.ax_pol.plot([], [], "k*", markersize=16)[0]

        self.linha, = self.ax_curva.plot([], [], color="0.75", label="episódio")
        self.media, = self.ax_curva.plot([], [], color="C0", label="média móvel (100)")
        self.ax_curva.set_xlabel("episódio")
        self.ax_curva.set_ylabel("canos atravessados")
        self.ax_curva.legend(loc="upper left")
        self.fig.tight_layout()

    def atualizar(self, Q, visitas, pontos, vy=None, celula=None, titulo=""):
        # Q tem 4 dimensões (dx, dy, vy, ação). Para desenhar em 2D:
        #  - sem vy: média sobre as velocidades visitadas
        #  - com vy: a "fatia" da velocidade atual do pássaro (usado na demonstração)
        if vy is None:
            n = visitas.sum(axis=2)                        # (dx, dy, ação)
            q2d = (Q * visitas).sum(axis=2) / np.maximum(n, 1)
            sufixo = "(média nas velocidades)"
        else:
            n = visitas[:, :, vy]
            q2d = Q[:, :, vy]
            if vy == 0:
                sufixo = "(subindo rápido)"
            elif vy == N_VY - 1:
                sufixo = "(caindo rápido)"
            else:
                sufixo = f"(vel. {BINS_VY[vy - 1]:+.2f} a {BINS_VY[vy]:+.2f})"

        visto = n.sum(axis=2) > 0                          # células nunca visitadas ficam em branco
        valor = np.where(visto, q2d.max(axis=2), np.nan)
        politica = np.where(visto, q2d.argmax(axis=2), np.nan)

        # imshow espera (linhas = eixo y, colunas = eixo x) -> transpor para (dy, dx)
        # as faixas extremas (fora do linspace) são cortadas para caber no "extent"
        self.img_v.set_data(valor.T[1:-1, 1:-1])
        if np.isfinite(valor).any():
            self.img_v.set_clim(np.nanmin(valor), np.nanmax(valor))
        self.img_pol.set_data(politica.T[1:-1, 1:-1])
        self.ax_v.set_title(f"Valor dos estados {sufixo}")
        self.ax_pol.set_title(f"Política aprendida {sufixo}")

        if celula is not None:
            cx = np.clip(celula[0], 1, N_DX - 2)
            cy = np.clip(celula[1], 1, N_DY - 2)
            x = (BINS_DX[cx - 1] + BINS_DX[cx]) / 2
            y = (BINS_DY[cy - 1] + BINS_DY[cy]) / 2
            self.marca.set_data([x], [y])

        if pontos:
            ep = np.arange(1, len(pontos) + 1)
            mm = np.convolve(pontos, np.ones(100) / 100, mode="valid") if len(pontos) >= 100 else []
            self.linha.set_data(ep, pontos)
            self.media.set_data(np.arange(100, len(pontos) + 1), mm)
            self.ax_curva.relim()
            self.ax_curva.autoscale_view()
        self.ax_curva.set_title(titulo)
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


# ----------------------------------------------------------------------------
# Treinamento (sem interface gráfica do jogo, para ser rápido)
# ----------------------------------------------------------------------------
def treinar(episodios, painel=None, atualizar_cada=100):
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=None)
    Q = np.zeros((N_DX, N_DY, N_VY, N_ACOES))
    visitas = np.zeros_like(Q, dtype=np.int64)
    rng = np.random.default_rng(42)
    epsilon = EPSILON
    pontos = []

    inicio = time.time()
    for episodio in range(episodios):
        obs, info = env.reset(seed=episodio)
        estado = discretizar(obs)
        terminou = False

        while not terminou:
            # Escolher a ação (epsilon-greedy)
            if rng.random() < epsilon:
                acao = 1 if rng.random() < PROB_FLAP_EXPLORACAO else 0  # exploração
            else:
                acao = int(np.argmax(Q[estado]))                        # explotação

            obs, recompensa, terminated, truncated, info = env.step(acao)
            proximo_estado = discretizar(obs)
            if terminated:
                recompensa = RECOMPENSA_MORTE

            # Atualização do Q-learning. Em estado terminal não existe valor futuro.
            alvo = recompensa if terminated else recompensa + GAMMA * np.max(Q[proximo_estado])
            Q[estado + (acao,)] += ALPHA * (alvo - Q[estado + (acao,)])
            visitas[estado + (acao,)] += 1

            estado = proximo_estado
            terminou = terminated or truncated or info["score"] >= LIMITE_PONTOS_TREINO

        pontos.append(info["score"])
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        if (episodio + 1) % atualizar_cada == 0:
            media = np.mean(pontos[-atualizar_cada:])
            print(f"Episódio {episodio + 1:5d} | média {media:7.2f} canos | "
                  f"máx {max(pontos[-atualizar_cada:]):4d} | eps {epsilon:.3f} | "
                  f"{time.time() - inicio:6.1f}s")
            if painel:
                painel.atualizar(Q, visitas, pontos, titulo=f"Treino: episódio {episodio + 1}")

    env.close()
    np.save(ARQUIVO_QTABLE, Q)
    np.save(ARQUIVO_QTABLE.replace(".npy", "_visitas.npy"), visitas)
    print(f"Tabela Q salva em {ARQUIVO_QTABLE} (forma {Q.shape})")
    return Q, visitas, pontos


# ----------------------------------------------------------------------------
# Demonstração com o jogo na tela
# ----------------------------------------------------------------------------
def jogar(Q, visitas, pontos, painel=None, partidas=3):
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode="human")
    for partida in range(1, partidas + 1):
        obs, info = env.reset()
        terminou, passo = False, 0
        while not terminou:
            estado = discretizar(obs)
            acao = int(np.argmax(Q[estado]))  # só explotação: política aprendida
            obs, recompensa, terminated, truncated, info = env.step(acao)
            terminou = terminated or truncated
            passo += 1
            # Atualizar o painel a cada 5 frames (a cada frame deixaria o jogo lento)
            if painel and passo % 5 == 0:
                painel.atualizar(Q, visitas, pontos, vy=estado[2], celula=estado,
                                 titulo=f"Partida {partida}: {info['score']} canos")
        print(f"Partida {partida}: {info['score']} canos")
        time.sleep(1)
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodios", type=int, default=2000)
    p.add_argument("--carregar", action="store_true", help="usar a tabela Q salva, sem treinar")
    p.add_argument("--sem-graficos", action="store_true", help="não abrir a janela do matplotlib")
    p.add_argument("--partidas", type=int, default=3)
    args = p.parse_args()

    painel = None if args.sem_graficos else Painel()

    if args.carregar:
        Q = np.load(ARQUIVO_QTABLE)
        visitas = np.load(ARQUIVO_QTABLE.replace(".npy", "_visitas.npy"))
        pontos = []
    else:
        Q, visitas, pontos = treinar(args.episodios, painel)

    print("Treinamento concluído! Mostrando o agente jogando...")
    jogar(Q, visitas, pontos, painel, args.partidas)

    if painel:
        plt.ioff()
        plt.show()  # mantém os gráficos abertos até fechar a janela
