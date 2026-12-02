"""
Q-learning tabular para Flappy Bird (Gymnasium + flappy-bird-gymnasium).

Durante o treino, algumas partidas são exibidas na tela (pygame) ENQUANTO o agente
aprende, e a tabela Q é desenhada ao vivo no matplotlib ao mesmo tempo.

A forma mais simples de usar é pela tela inicial:
    python iniciar_algoritmo.py

Dependências:
    pip install gymnasium flappy-bird-gymnasium numpy matplotlib

Uso direto pela linha de comando:
    python flappy.py                         # treina mostrando 1 partida a cada 100 episódios
    python flappy.py --mostrar-cada 50       # mostra partidas com mais frequência (treino mais lento)
    python flappy.py --fps 120               # acelera as partidas exibidas
    python flappy.py --carregar              # pula o treino e usa qtable_flappy.npy
    python flappy.py --alpha 0.1 --gamma 0.9 # muda os hiperparâmetros
    python flappy.py --sem-tabela --sem-mapas --sem-q-atual   # escolhe as saídas
    python flappy.py --sem-graficos          # sem matplotlib e sem jogo durante o treino (mais rápido)
"""

import argparse
import os
import time
from dataclasses import asdict, fields
from pathlib import Path

# Posição da janela do jogo (precisa ser definida antes de o pygame abrir a tela)
os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "10,40")

import flappy_bird_gymnasium  # noqa: E402,F401  (o import registra o ambiente "FlappyBird-v0")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from discretizacao import N_ACOES, N_DX, N_DY, N_ESTADOS, N_VY, discretizar  # noqa: E402
from parametros import Execucao, Parametros  # noqa: E402
from visualizacao import Visualizacao  # noqa: E402

PASTA = Path(__file__).resolve().parent
ARQUIVO_QTABLE = PASTA / "qtable_flappy.npy"
ARQUIVO_VISITAS = PASTA / "qtable_flappy_visitas.npy"
ARQUIVO_CSV = PASTA / "qtable_flappy.csv"


def salvar_csv(Q, visitas, arquivo=ARQUIVO_CSV):
    """Exporta a tabela Q completa (1944 linhas) para abrir no Excel/LibreOffice."""
    linhas = []
    for dx in range(N_DX):
        for dy in range(N_DY):
            for vy in range(N_VY):
                q = Q[dx, dy, vy]
                linhas.append([dx, dy, vy, q[0], q[1], visitas[dx, dy, vy].sum()])
    np.savetxt(arquivo, np.array(linhas), delimiter=";", fmt=["%d"] * 3 + ["%.5f"] * 2 + ["%d"],
               header="dx;dy;vy;Q_nada;Q_bater_asas;visitas", comments="")
    print(f"Tabela Q completa exportada em {arquivo.name}")


# ----------------------------------------------------------------------------
# Um episódio de Q-learning
# ----------------------------------------------------------------------------
def rodar_episodio(env, Q, visitas, epsilon, rng, par, seed=None, aprender=True,
                   viz=None, pontos=None, titulo="", limite_pontos=None):
    obs, info = env.reset(seed=seed)
    estado = discretizar(obs)
    terminou = False

    while not terminou:
        # Escolher a ação (epsilon-greedy)
        if aprender and rng.random() < epsilon:
            acao = 1 if rng.random() < par.prob_flap_exploracao else 0  # exploração
        else:
            acao = int(np.argmax(Q[estado]))                            # explotação

        obs, recompensa, terminated, truncated, info = env.step(acao)
        proximo_estado = discretizar(obs)

        if aprender:
            if terminated:
                recompensa = par.recompensa_morte
            # Atualização do Q-learning. Em estado terminal não existe valor futuro.
            alvo = recompensa if terminated else recompensa + par.gamma * np.max(Q[proximo_estado])
            Q[estado + (acao,)] += par.alpha * (alvo - Q[estado + (acao,)])
            visitas[estado + (acao,)] += 1

        # Envia a tabela Q para o processo dos gráficos (não espera o desenho: o jogo não trava)
        if viz:
            viz.atualizar(Q, visitas, pontos, estado=estado, acao=acao,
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


def criar_env_rapido():
    return gym.make("FlappyBird-v0", use_lidar=False, render_mode=None)


# ----------------------------------------------------------------------------
# Treinamento: a maioria dos episódios roda sem tela (rápido);
# a cada `mostrar_cada` episódios, um é exibido no pygame com a tabela Q ao vivo.
# ----------------------------------------------------------------------------
def treinar(par, episodios, viz=None, animacao=True, mostrar_cada=100, fps=60, exportar_csv=True):
    env_rapido = criar_env_rapido()
    env_tela = criar_env_tela(fps) if (animacao and mostrar_cada > 0) else None

    Q = np.zeros((N_DX, N_DY, N_VY, N_ACOES))
    visitas = np.zeros_like(Q, dtype=np.int64)
    rng = np.random.default_rng(42)
    epsilon = par.epsilon
    pontos = []
    inicio = time.time()

    for episodio in range(episodios):
        titulo = f"TREINO - episódio {episodio + 1}"
        exibir = env_tela is not None and (episodio % mostrar_cada == 0 or episodio == episodios - 1)
        if exibir:
            score = rodar_episodio(env_tela, Q, visitas, epsilon, rng, par, seed=episodio,
                                   viz=viz, pontos=pontos, titulo=titulo,
                                   limite_pontos=par.limite_pontos)
        else:
            score = rodar_episodio(env_rapido, Q, visitas, epsilon, rng, par, seed=episodio,
                                   limite_pontos=par.limite_pontos)
            if env_tela is not None:
                pygame.event.pump()  # mantém a janela do jogo respondendo entre exibições

        pontos.append(score)
        epsilon = max(par.epsilon_min, epsilon * par.epsilon_decay)

        # entre as partidas exibidas, os gráficos continuam acompanhando o treino
        if viz and not exibir:
            viz.atualizar(Q, visitas, pontos, titulo=titulo)

        if (episodio + 1) % 100 == 0:
            print(f"Episódio {episodio + 1:5d} | média {np.mean(pontos[-100:]):7.2f} canos | "
                  f"máx {max(pontos[-100:]):4d} | eps {epsilon:.3f} | "
                  f"{time.time() - inicio:6.1f}s")

    env_rapido.close()
    if viz:
        viz.atualizar(Q, visitas, pontos, titulo=f"TREINO concluído - {episodios} episódios", forcar=True)
    np.save(ARQUIVO_QTABLE, Q)
    np.save(ARQUIVO_VISITAS, visitas)
    print(f"Tabela Q salva em {ARQUIVO_QTABLE.name} (forma {Q.shape})")
    if exportar_csv:
        salvar_csv(Q, visitas)
    return Q, visitas, pontos, env_tela


# ----------------------------------------------------------------------------
# Demonstração final: só a política aprendida, sem exploração e sem aprender
# ----------------------------------------------------------------------------
def jogar(Q, visitas, pontos, par, viz=None, animacao=True, partidas=3, fps=60, env=None):
    if partidas <= 0:
        if env is not None:
            env.close()
        return
    if animacao:
        env = env or criar_env_tela(fps)
        limite = None                    # na tela, joga até errar (use "Parar" para interromper)
    else:
        if env is not None:
            env.close()
        env = criar_env_rapido()
        limite = par.limite_pontos       # sem tela, um agente perfeito jogaria para sempre
    for partida in range(1, partidas + 1):
        score = rodar_episodio(env, Q, visitas, 0.0, None, par, aprender=False,
                               viz=viz if animacao else None, pontos=pontos,
                               titulo=f"DEMONSTRAÇÃO - partida {partida}", limite_pontos=limite)
        print(f"Partida {partida}: {score} canos")
        if animacao:
            time.sleep(1)
    env.close()


def ler_argumentos():
    p = argparse.ArgumentParser(description="Q-learning tabular para Flappy Bird")

    exe = Execucao()
    p.add_argument("--episodios", type=int, default=exe.episodios)
    p.add_argument("--mostrar-cada", type=int, default=exe.mostrar_cada,
                   help="exibir 1 episódio de treino a cada N (0 = nunca)")
    p.add_argument("--fps", type=int, default=exe.fps, help="velocidade das partidas exibidas")
    p.add_argument("--partidas", type=int, default=exe.partidas,
                   help="partidas de demonstração ao final")
    p.add_argument("--intervalo-graficos", type=float, default=exe.intervalo_graficos,
                   help="tempo mínimo (s) entre redesenhos de cada janela")
    p.add_argument("--carregar", action="store_true", help="usar a tabela Q salva, sem treinar")

    hiper = p.add_argument_group("hiperparâmetros do Q-learning")
    for f in fields(Parametros):
        hiper.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)

    saidas = p.add_argument_group("saídas (todas ligadas por padrão)")
    saidas.add_argument("--sem-animacao", action="store_true", help="não abrir o jogo no pygame")
    saidas.add_argument("--sem-tabela", action="store_true", help="não mostrar a tabela Q numérica")
    saidas.add_argument("--sem-mapas", action="store_true", help="não mostrar os mapas de valor/política")
    saidas.add_argument("--sem-q-atual", action="store_true", help="não mostrar o Q do estado atual")
    saidas.add_argument("--sem-curva", action="store_true", help="não mostrar a curva de aprendizado")
    saidas.add_argument("--sem-csv", action="store_true", help="não exportar a tabela Q em CSV")
    saidas.add_argument("--sem-graficos", action="store_true",
                        help="atalho: nenhum gráfico e nenhuma partida exibida durante o treino")
    args = p.parse_args()

    if args.sem_graficos:
        args.sem_tabela = args.sem_mapas = args.sem_q_atual = args.sem_curva = True
        args.mostrar_cada = 0
    return args


def main():
    args = ler_argumentos()
    par = Parametros(**{f.name: getattr(args, f.name) for f in fields(Parametros)})
    animacao = not args.sem_animacao

    print(f"Espaço de estados: {N_DX} x {N_DY} x {N_VY} = {N_ESTADOS} estados, "
          f"{N_ACOES} ações -> tabela Q com {N_ESTADOS * N_ACOES} valores")
    print("Parâmetros: " + ", ".join(f"{k}={v}" for k, v in asdict(par).items()))

    viz = Visualizacao(mapas=not args.sem_mapas, q_atual=not args.sem_q_atual,
                       curva=not args.sem_curva, tabela=not args.sem_tabela,
                       intervalo=args.intervalo_graficos)
    env_tela = None

    if args.carregar:
        Q = np.load(ARQUIVO_QTABLE)
        if ARQUIVO_VISITAS.exists():
            visitas = np.load(ARQUIVO_VISITAS)
        else:
            visitas = (Q != 0).astype(np.int64)
        pontos = []
        print(f"Tabela Q carregada de {ARQUIVO_QTABLE.name}")
        if viz:
            viz.atualizar(Q, visitas, pontos, titulo="Tabela Q carregada", forcar=True)
    else:
        Q, visitas, pontos, env_tela = treinar(par, args.episodios, viz, animacao,
                                               args.mostrar_cada, args.fps, not args.sem_csv)
        print("Treinamento concluído!")

    if args.partidas > 0:
        print("Mostrando o agente jogando..." if animacao else "Testando o agente (sem tela)...")
    jogar(Q, visitas, pontos, par, viz, animacao, args.partidas, args.fps, env=env_tela)

    viz.encerrar()  # mantém os gráficos abertos até o usuário fechar as janelas


if __name__ == "__main__":
    main()
