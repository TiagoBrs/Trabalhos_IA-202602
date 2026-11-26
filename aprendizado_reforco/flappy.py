"""
Q-learning tabular para Flappy Bird (Gymnasium + flappy-bird-gymnasium).

Durante o treino, algumas partidas são exibidas na tela (pygame) ENQUANTO o agente
aprende, e a tabela Q é desenhada ao vivo no matplotlib ao mesmo tempo.

Dependências:
    pip install gymnasium flappy-bird-gymnasium numpy matplotlib

Uso:
    python flappy_qlearning.py                    # treina mostrando 1 partida a cada 250 episódios
    python flappy_qlearning.py --mostrar-cada 50  # mostra partidas com mais frequência (treino mais lento)
    python flappy_qlearning.py --mostrar-cada 1   # mostra TODAS as partidas (muito lento, só para ver o início)
    python flappy_qlearning.py --fps 120          # acelera as partidas exibidas
    python flappy_qlearning.py --carregar         # pula o treino e usa qtable_flappy.npy
    python flappy_qlearning.py --sem-graficos     # sem matplotlib e sem jogo durante o treino (mais rápido)
"""

import argparse
import time

import flappy_bird_gymnasium  # noqa: F401  (o import registra o ambiente "FlappyBird-v0")
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pygame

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
LIMITE_PONTOS_TREINO = 300  # encerra o episódio de treino ao passar N canos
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


# ----------------------------------------------------------------------------
# A tabela Q em números (linhas = estados, colunas = ações)
# ----------------------------------------------------------------------------
class TabelaQ:
    """Janela que mostra a tabela Q como matriz numérica, igual ao print(qtable) do Taxi.

    A tabela completa tem 1944 linhas, então a janela mostra LINHAS_VISIVEIS estados
    visitados ao redor do estado atual. A linha amarela é o estado em que o pássaro está;
    a célula em negrito/verde é a melhor ação desse estado; a célula contornada é a
    ação que acabou de ser escolhida (e cujo valor acabou de ser atualizado).
    """

    LINHAS_VISIVEIS = 20
    COLUNAS = ["estado (dx, dy, vy)", "Q(s, nada)", "Q(s, bater asas)", "visitas"]

    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(7, 8))
        self.fig.canvas.manager.set_window_title("Tabela Q (matriz estado x ação)")
        self.ax.axis("off")
        vazio = [[""] * 4 for _ in range(self.LINHAS_VISIVEIS)]
        self.tab = self.ax.table(cellText=vazio, colLabels=self.COLUNAS, loc="center",
                                 cellLoc="center", colWidths=[0.34, 0.22, 0.26, 0.16])
        self.tab.auto_set_font_size(False)
        self.tab.set_fontsize(10)
        self.tab.scale(1, 1.45)
        for j in range(4):
            self.tab[0, j].set_facecolor("#dddddd")
            self.tab[0, j].get_text().set_weight("bold")
        self.titulo = self.fig.suptitle("", fontsize=11)
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02)

    def atualizar(self, Q, visitas, estado=None, acao=None):
        n_por_estado = visitas.sum(axis=3)
        visitados = [tuple(int(x) for x in e) for e in np.argwhere(n_por_estado > 0)]  # ordem: dx, dy, vy
        if not visitados:
            return

        if estado is not None and estado in visitados:
            # janela de linhas centrada no estado atual
            i = visitados.index(estado)
            ini = max(0, min(i - self.LINHAS_VISIVEIS // 2, len(visitados) - self.LINHAS_VISIVEIS))
            linhas = visitados[ini:ini + self.LINHAS_VISIVEIS]
        else:
            # sem estado atual: os estados mais visitados
            linhas = sorted(visitados, key=lambda e: -n_por_estado[e])[:self.LINHAS_VISIVEIS]
            linhas.sort()

        for r in range(self.LINHAS_VISIVEIS):
            celulas = [self.tab[r + 1, j] for j in range(4)]
            for c in celulas:
                c.set_facecolor("white")
                c.set_edgecolor("black")
                c.set_linewidth(0.5)
                c.get_text().set_weight("normal")
            if r >= len(linhas):
                for c in celulas:
                    c.get_text().set_text("")
                continue

            e = linhas[r]
            q = Q[e]
            celulas[0].get_text().set_text(str(e))
            celulas[1].get_text().set_text(f"{q[0]:+.3f}")
            celulas[2].get_text().set_text(f"{q[1]:+.3f}")
            celulas[3].get_text().set_text(str(int(n_por_estado[e])))

            melhor = celulas[1 + int(np.argmax(q))]
            melhor.get_text().set_weight("bold")
            melhor.set_facecolor("#c8f0c8")
            if e == estado:
                for c in celulas:
                    if c is not melhor:
                        c.set_facecolor("#fff3a0")
                if acao is not None:
                    escolhida = celulas[1 + acao]
                    escolhida.set_edgecolor("red")
                    escolhida.set_linewidth(2.5)

        self.titulo.set_text(f"Tabela Q: {len(visitados)} estados visitados de {N_ESTADOS}"
                             f"\n(amarelo = estado atual, verde = melhor ação, "
                             f"vermelho = ação atualizada agora)")
        self.fig.canvas.draw_idle()


def salvar_csv(Q, visitas, arquivo="qtable_flappy.csv"):
    """Exporta a tabela Q completa (1944 linhas) para abrir no Excel/LibreOffice."""
    linhas = []
    for dx in range(N_DX):
        for dy in range(N_DY):
            for vy in range(N_VY):
                q = Q[dx, dy, vy]
                linhas.append([dx, dy, vy, q[0], q[1], visitas[dx, dy, vy].sum()])
    np.savetxt(arquivo, np.array(linhas), delimiter=";", fmt=["%d"] * 3 + ["%.5f"] * 2 + ["%d"],
               header="dx;dy;vy;Q_nada;Q_bater_asas;visitas", comments="")
    print(f"Tabela Q completa exportada em {arquivo}")


# ----------------------------------------------------------------------------
# Visualização da tabela Q com matplotlib
# ----------------------------------------------------------------------------
class Painel:
    """Janela com 4 gráficos: valor dos estados, política, Q do estado atual e curva de pontos."""

    def __init__(self):
        plt.ion()
        self.fig, eixos = plt.subplots(2, 2, figsize=(13, 9))
        (self.ax_v, self.ax_pol), (self.ax_q, self.ax_curva) = eixos
        self.fig.canvas.manager.set_window_title("Q-learning - Flappy Bird")
        vazio = np.full((N_DY - 2, N_DX - 2), np.nan)
        ext = (BINS_DX[0], BINS_DX[-1], BINS_DY[0], BINS_DY[-1])
        kw = dict(origin="lower", aspect="auto", extent=ext)

        # 1) valor de cada estado: max_a Q(s, a)
        self.img_v = self.ax_v.imshow(vazio, cmap="viridis", **kw)
        self.fig.colorbar(self.img_v, ax=self.ax_v, label="max Q(s, a)")
        # 2) política: ação de maior valor em cada estado
        self.img_pol = self.ax_pol.imshow(vazio, cmap="coolwarm", vmin=0, vmax=1, **kw)
        cb = self.fig.colorbar(self.img_pol, ax=self.ax_pol, ticks=[0, 1])
        cb.ax.set_yticklabels(["nada", "bater asas"])
        for ax in (self.ax_v, self.ax_pol):
            ax.set_xlabel("distância horizontal até o cano")
            ax.set_ylabel("pássaro acima (+) / abaixo (−) da abertura")
        self.marcas = [ax.plot([], [], "k*", markersize=16, markerfacecolor="white")[0]
                       for ax in (self.ax_v, self.ax_pol)]

        # 3) valores Q do estado em que o pássaro está agora
        self.barras = self.ax_q.bar(["nada", "bater asas"], [0, 0], color=["C0", "C3"])
        self.ax_q.axhline(0, color="k", lw=0.8)
        self.ax_q.set_ylabel("Q(s, a)")
        self.texto_q = [self.ax_q.text(i, 0, "", ha="center", va="bottom") for i in range(2)]

        # 4) curva de aprendizado
        self.linha, = self.ax_curva.plot([], [], color="0.75", label="episódio")
        self.media, = self.ax_curva.plot([], [], color="C0", label="média móvel (100)")
        self.ax_curva.set_xlabel("episódio")
        self.ax_curva.set_ylabel("canos atravessados")
        self.ax_curva.legend(loc="upper left")
        self.fig.tight_layout(rect=(0, 0, 1, 0.95))
        self.fig.subplots_adjust(hspace=0.35)

        # Segunda janela: a tabela Q em números
        self.tabela = TabelaQ()

    def atualizar(self, Q, visitas, pontos, estado=None, acao=None, titulo=""):
        """Redesenha a tabela Q.

        Q tem 4 dimensões (dx, dy, vy, ação). Para desenhar em 2D:
          - sem estado atual: média sobre as velocidades (ponderada pelas visitas)
          - com estado atual: a "fatia" da velocidade em que o pássaro está agora
        """
        if estado is None:
            n = visitas.sum(axis=2)                        # (dx, dy, ação)
            q2d = (Q * visitas).sum(axis=2) / np.maximum(n, 1)
            sufixo = "média nas velocidades"
        else:
            n = visitas[:, :, estado[2]]
            q2d = Q[:, :, estado[2]]
            sufixo = descricao_velocidade(estado[2])

        visto = n.sum(axis=2) > 0                          # estados nunca visitados ficam em branco
        valor = np.where(visto, q2d.max(axis=2), np.nan)
        politica = np.where(visto, q2d.argmax(axis=2), np.nan)

        # imshow espera (linhas = eixo y, colunas = eixo x) -> transpor para (dy, dx).
        # As faixas das pontas (fora do linspace) são cortadas para caber no "extent".
        self.img_v.set_data(valor.T[1:-1, 1:-1])
        if np.isfinite(valor).any():
            self.img_v.set_clim(np.nanmin(valor), np.nanmax(valor))
        self.img_pol.set_data(politica.T[1:-1, 1:-1])
        self.ax_v.set_title(f"Valor dos estados ({sufixo})")
        self.ax_pol.set_title(f"Política aprendida ({sufixo})")

        if estado is not None:
            cx = np.clip(estado[0], 1, N_DX - 2)
            cy = np.clip(estado[1], 1, N_DY - 2)
            x = (BINS_DX[cx - 1] + BINS_DX[cx]) / 2
            y = (BINS_DY[cy - 1] + BINS_DY[cy]) / 2
            for m in self.marcas:
                m.set_data([x], [y])
            qs = Q[estado]
            for i, (b, t) in enumerate(zip(self.barras, self.texto_q)):
                b.set_height(qs[i])
                b.set_edgecolor("k" if i == acao else "none")
                b.set_linewidth(3)
                t.set_position((i, max(qs[i], 0)))
                t.set_text(f"{qs[i]:.2f}")
            lim = max(1.0, np.abs(Q).max()) * 1.1
            self.ax_q.set_ylim(-lim, lim)
            self.ax_q.set_title(f"Q do estado atual {estado}  (contorno = ação escolhida)")
        else:
            for m in self.marcas:
                m.set_data([], [])

        if pontos:
            ep = np.arange(1, len(pontos) + 1)
            self.linha.set_data(ep, pontos)
            if len(pontos) >= 100:
                mm = np.convolve(pontos, np.ones(100) / 100, mode="valid")
                self.media.set_data(np.arange(100, len(pontos) + 1), mm)
            self.ax_curva.relim()
            self.ax_curva.autoscale_view()

        self.tabela.atualizar(Q, visitas, estado, acao)

        n_visitados = int((visitas.sum(axis=3) > 0).sum())
        self.fig.suptitle(f"{titulo}   |   estados visitados: {n_visitados} de {N_ESTADOS} "
                          f"({N_ESTADOS * N_ACOES} valores Q)", fontsize=12)
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


# ----------------------------------------------------------------------------
# Um episódio de Q-learning
# ----------------------------------------------------------------------------
def rodar_episodio(env, Q, visitas, epsilon, rng, seed=None, aprender=True,
                   painel=None, pontos=None, titulo="", atualizar_cada_frames=3,
                   limite_pontos=None):
    obs, info = env.reset(seed=seed)
    estado = discretizar(obs)
    terminou, frame = False, 0

    while not terminou:
        # Escolher a ação (epsilon-greedy)
        if aprender and rng.random() < epsilon:
            acao = 1 if rng.random() < PROB_FLAP_EXPLORACAO else 0  # exploração
        else:
            acao = int(np.argmax(Q[estado]))                        # explotação

        obs, recompensa, terminated, truncated, info = env.step(acao)
        proximo_estado = discretizar(obs)

        if aprender:
            if terminated:
                recompensa = RECOMPENSA_MORTE
            # Atualização do Q-learning. Em estado terminal não existe valor futuro.
            alvo = recompensa if terminated else recompensa + GAMMA * np.max(Q[proximo_estado])
            Q[estado + (acao,)] += ALPHA * (alvo - Q[estado + (acao,)])
            visitas[estado + (acao,)] += 1

        # Atualiza o painel ao mesmo tempo que o jogo roda
        frame += 1
        if painel and frame % atualizar_cada_frames == 0:
            painel.atualizar(Q, visitas, pontos, estado=estado, acao=acao,
                             titulo=f"{titulo} - {info['score']} canos")

        estado = proximo_estado
        terminou = terminated or truncated
        if limite_pontos and info["score"] >= limite_pontos:
            terminou = True

    return info["score"]


def criar_env_tela(fps):
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode="human")
    # metadata é um dicionário da classe: copiar antes de mudar o fps
    env.unwrapped.metadata = {**env.unwrapped.metadata, "render_fps": fps}
    return env


# ----------------------------------------------------------------------------
# Treinamento: a maioria dos episódios roda sem tela (rápido);
# a cada `mostrar_cada` episódios, um é exibido no pygame com a tabela Q ao vivo.
# ----------------------------------------------------------------------------
def treinar(episodios, painel=None, mostrar_cada=250, fps=60):
    env_rapido = gym.make("FlappyBird-v0", use_lidar=False, render_mode=None)
    env_tela = criar_env_tela(fps) if (painel and mostrar_cada) else None

    Q = np.zeros((N_DX, N_DY, N_VY, N_ACOES))
    visitas = np.zeros_like(Q, dtype=np.int64)
    rng = np.random.default_rng(42)
    epsilon = EPSILON
    pontos = []
    inicio = time.time()

    for episodio in range(episodios):
        exibir = env_tela is not None and (episodio % mostrar_cada == 0 or episodio == episodios - 1)
        if exibir:
            score = rodar_episodio(env_tela, Q, visitas, epsilon, rng, seed=episodio,
                                   painel=painel, pontos=pontos,
                                   titulo=f"TREINO - episódio {episodio + 1}",
                                   limite_pontos=LIMITE_PONTOS_TREINO)
        else:
            score = rodar_episodio(env_rapido, Q, visitas, epsilon, rng, seed=episodio,
                                   limite_pontos=LIMITE_PONTOS_TREINO)
            if env_tela is not None:
                pygame.event.pump()  # mantém a janela do jogo respondendo entre exibições

        pontos.append(score)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        if (episodio + 1) % 100 == 0:
            print(f"Episódio {episodio + 1:5d} | média {np.mean(pontos[-100:]):7.2f} canos | "
                  f"máx {max(pontos[-100:]):4d} | eps {epsilon:.3f} | "
                  f"{time.time() - inicio:6.1f}s")
            if painel:
                painel.atualizar(Q, visitas, pontos, titulo=f"TREINO - episódio {episodio + 1}")

    env_rapido.close()
    np.save(ARQUIVO_QTABLE, Q)
    np.save(ARQUIVO_QTABLE.replace(".npy", "_visitas.npy"), visitas)
    print(f"Tabela Q salva em {ARQUIVO_QTABLE} (forma {Q.shape})")
    salvar_csv(Q, visitas)
    return Q, visitas, pontos, env_tela


# ----------------------------------------------------------------------------
# Demonstração final: só a política aprendida, sem exploração e sem aprender
# ----------------------------------------------------------------------------
def jogar(Q, visitas, pontos, painel=None, partidas=3, fps=60, env=None):
    env = env or criar_env_tela(fps)
    for partida in range(1, partidas + 1):
        score = rodar_episodio(env, Q, visitas, 0.0, None, aprender=False,
                               painel=painel, pontos=pontos, titulo=f"DEMONSTRAÇÃO - partida {partida}",
                               atualizar_cada_frames=5)
        print(f"Partida {partida}: {score} canos")
        time.sleep(1)
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodios", type=int, default=1000)
    p.add_argument("--mostrar-cada", type=int, default=100,
                   help="exibir 1 episódio de treino a cada N (0 = nunca)")
    p.add_argument("--fps", type=int, default=60, help="velocidade das partidas exibidas")
    p.add_argument("--carregar", action="store_true", help="usar a tabela Q salva, sem treinar")
    p.add_argument("--sem-graficos", action="store_true", help="treino sem matplotlib e sem jogo")
    p.add_argument("--partidas", type=int, default=3)
    args = p.parse_args()

    print(f"Espaço de estados: {N_DX} x {N_DY} x {N_VY} = {N_ESTADOS} estados, "
          f"{N_ACOES} ações -> tabela Q com {N_ESTADOS * N_ACOES} valores")

    painel = None if args.sem_graficos else Painel()
    env_tela = None

    if args.carregar:
        Q = np.load(ARQUIVO_QTABLE)
        visitas = np.load(ARQUIVO_QTABLE.replace(".npy", "_visitas.npy"))
        pontos = []
    else:
        Q, visitas, pontos, env_tela = treinar(args.episodios, painel, args.mostrar_cada, args.fps)

    print("Treinamento concluído! Mostrando o agente jogando...")
    jogar(Q, visitas, pontos, painel, args.partidas, args.fps, env=env_tela)

    if painel:
        plt.ioff()
        plt.show()  # mantém os gráficos abertos até fechar a janela