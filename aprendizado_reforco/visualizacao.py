"""
Janelas do matplotlib que mostram a tabela Q ao vivo.

Por que a animação travava antes: a cada 3 quadros do jogo TODAS as janelas eram
redesenhadas com plt.pause() no mesmo processo do jogo, e o jogo ficava parado
esperando o desenho terminar (só a tabela leva ~100 ms para desenhar).

Agora:
  - os gráficos rodam em um PROCESSO SEPARADO: o jogo só envia uma cópia da tabela Q
    (algumas dezenas de KB) e segue em frente, sem esperar nenhum desenho;
  - cada saída é uma janela própria, criada apenas se tiver sido escolhida;
  - cada janela é redesenhada no máximo a cada `intervalo` segundos;
  - o layout é calculado uma única vez e depois fixado, com espaço reservado para
    títulos e legendas (nada fica sobreposto e o redesenho fica mais rápido).
"""

import multiprocessing as mp
import queue
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from discretizacao import BINS_DX, BINS_DY, N_DX, N_DY, N_ESTADOS, descricao_velocidade


def posicionar_janela(fig, x, y):
    """Move a janela para (x, y) na tela, quando o backend permite."""
    try:
        janela = fig.canvas.manager.window
        if hasattr(janela, "wm_geometry"):      # TkAgg
            janela.wm_geometry(f"+{x}+{y}")
        elif hasattr(janela, "move"):           # QtAgg
            janela.move(x, y)
    except Exception:
        pass


class Janela:
    """Base das janelas: uma figura com layout fixo e controle de quando redesenhar."""

    intervalo_minimo = 0.0   # algumas janelas (a tabela) são mais caras e redesenham menos

    def __init__(self, titulo, figsize, posicao, layout="constrained"):
        self.fig = plt.figure(figsize=figsize, layout=layout)
        self.fig.canvas.manager.set_window_title(titulo)
        self.posicao = posicao
        self.ultima = -np.inf

    def aberta(self):
        return plt.fignum_exists(self.fig.number)

    def finalizar(self):
        """Calcula o layout uma vez (com os textos de tamanho máximo) e o congela."""
        self.fig.canvas.draw()
        try:
            self.fig.set_layout_engine("none")
        except AttributeError:                  # matplotlib < 3.6
            self.fig.set_constrained_layout(False)
        posicionar_janela(self.fig, *self.posicao)

    def atualizar(self, Q, visitas, pontos, estado, acao, titulo):
        raise NotImplementedError


class MapasQ(Janela):
    """Valor de cada estado (max_a Q) e política aprendida, em função de dx e dy."""

    def __init__(self, posicao):
        super().__init__("Mapas da tabela Q (valor e política)", (10.5, 4.8), posicao)
        self.ax_v, self.ax_pol = self.fig.subplots(1, 2)
        vazio = np.full((N_DY - 2, N_DX - 2), np.nan)
        ext = (BINS_DX[0], BINS_DX[-1], BINS_DY[0], BINS_DY[-1])
        kw = dict(origin="lower", aspect="auto", extent=ext)

        self.img_v = self.ax_v.imshow(vazio, cmap="viridis", **kw)
        self.fig.colorbar(self.img_v, ax=self.ax_v, label="max Q(s, a)")
        self.img_pol = self.ax_pol.imshow(vazio, cmap="coolwarm", vmin=0, vmax=1, **kw)
        cb = self.fig.colorbar(self.img_pol, ax=self.ax_pol, ticks=[0, 1])
        cb.ax.set_yticklabels(["nada", "bater\nasas"])

        for ax in (self.ax_v, self.ax_pol):
            ax.set_xlabel("distância horizontal até o cano")
        self.ax_v.set_ylabel("pássaro acima (+) / abaixo (−)\nda abertura")
        self.marcas = [ax.plot([], [], "k*", markersize=16, markerfacecolor="white")[0]
                       for ax in (self.ax_v, self.ax_pol)]

        # títulos sempre com 2 linhas: o espaço reservado no layout não muda depois
        self.ax_v.set_title("Valor dos estados\n(média nas velocidades)", fontsize=10)
        self.ax_pol.set_title("Política aprendida\n(média nas velocidades)", fontsize=10)
        self.status = self.fig.suptitle("TREINO - episódio 00000 - 000 canos\n"
                                        "estados visitados: 0000 de 1944", fontsize=11)

    def atualizar(self, Q, visitas, pontos, estado, acao, titulo):
        """Q tem 4 dimensões (dx, dy, vy, ação). Para desenhar em 2D:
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
            vmin, vmax = np.nanmin(valor), np.nanmax(valor)
            self.img_v.set_clim(vmin, vmax if vmax > vmin else vmin + 1e-6)
        self.img_pol.set_data(politica.T[1:-1, 1:-1])
        self.ax_v.set_title(f"Valor dos estados\n({sufixo})", fontsize=10)
        self.ax_pol.set_title(f"Política aprendida\n({sufixo})", fontsize=10)

        if estado is not None:
            cx = np.clip(estado[0], 1, N_DX - 2)
            cy = np.clip(estado[1], 1, N_DY - 2)
            x = (BINS_DX[cx - 1] + BINS_DX[cx]) / 2
            y = (BINS_DY[cy - 1] + BINS_DY[cy]) / 2
            for m in self.marcas:
                m.set_data([x], [y])
        else:
            for m in self.marcas:
                m.set_data([], [])

        n_visitados = int((visitas.sum(axis=3) > 0).sum())
        self.status.set_text(f"{titulo}\nestados visitados: {n_visitados} de {N_ESTADOS}")


class QEstadoAtual(Janela):
    """Barras com Q(s, nada) e Q(s, bater asas) do estado em que o pássaro está."""

    def __init__(self, posicao):
        super().__init__("Q do estado atual", (4.6, 3.9), posicao)
        self.ax = self.fig.subplots()
        self.barras = self.ax.bar(["nada", "bater asas"], [0, 0], color=["C0", "C3"], linewidth=3)
        self.ax.axhline(0, color="k", lw=0.8)
        self.ax.set_ylabel("Q(s, a)")
        self.ax.set_ylim(-1, 1)
        self.textos = [self.ax.text(i, 0, "", ha="center", va="bottom", fontsize=10)
                       for i in range(2)]
        self.ax.set_title("estado s = (00, 00, 0)\ncontorno preto = ação escolhida", fontsize=10)

    def atualizar(self, Q, visitas, pontos, estado, acao, titulo):
        if estado is None:
            return  # fora de uma partida não há "estado atual": mantém o último desenho
        qs = Q[estado]
        lim = max(1.0, float(np.abs(Q).max())) * 1.15
        self.ax.set_ylim(-lim, lim)
        for i, (b, t) in enumerate(zip(self.barras, self.textos)):
            b.set_height(qs[i])
            b.set_edgecolor("k" if i == acao else "none")
            acima = qs[i] >= 0
            # o texto fica um pouco afastado da barra para não encostar no contorno
            t.set_position((i, qs[i] + (0.03 if acima else -0.03) * lim))
            t.set_verticalalignment("bottom" if acima else "top")
            t.set_text(f"{qs[i]:+.2f}")
        self.ax.set_title(f"estado s = {estado}\ncontorno preto = ação escolhida", fontsize=10)


class CurvaAprendizado(Janela):
    """Canos atravessados por episódio e média móvel."""

    def __init__(self, posicao):
        super().__init__("Curva de aprendizado", (6.4, 3.9), posicao)
        self.ax = self.fig.subplots()
        self.linha, = self.ax.plot([], [], color="0.75", lw=0.8, label="episódio")
        self.media, = self.ax.plot([], [], color="C0", lw=2, label="média móvel (100)")
        self.ax.set_ylabel("canos atravessados")
        # legenda acima do gráfico (nunca cobre a curva); números ficam no rótulo do eixo x
        self.ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        self.ax.set_xlabel("episódio\núltimo: 0000  |  média (100): 0000.0  |  máx: 0000")

    def atualizar(self, Q, visitas, pontos, estado, acao, titulo):
        if len(pontos) == 0:
            return
        ep = np.arange(1, len(pontos) + 1)
        self.linha.set_data(ep, pontos)
        if len(pontos) >= 100:
            mm = np.convolve(pontos, np.ones(100) / 100, mode="valid")
            self.media.set_data(np.arange(100, len(pontos) + 1), mm)
        maximo = int(np.max(pontos))
        self.ax.set_xlim(0, max(10, len(pontos)))
        self.ax.set_ylim(0, max(1, maximo) * 1.05)
        self.ax.set_xlabel(f"episódio\núltimo: {int(pontos[-1])}  |  "
                           f"média (100): {np.mean(pontos[-100:]):.1f}  |  máx: {maximo}")


class TabelaQ(Janela):
    """A tabela Q em números (linhas = estados, colunas = ações), como o print(qtable) do Taxi.

    A tabela completa tem 1944 linhas, então a janela mostra LINHAS estados visitados ao
    redor do estado atual. A linha amarela é o estado em que o pássaro está; a célula em
    negrito/verde é a melhor ação desse estado; a célula contornada é a ação que acabou de
    ser escolhida (e cujo valor acabou de ser atualizado).
    """

    LINHAS = 20
    COLUNAS = ["estado (dx, dy, vy)", "Q(s, nada)", "Q(s, bater asas)", "visitas"]
    intervalo_minimo = 0.5   # desenhar uma tabela é caro: atualiza no máximo 2x por segundo

    def __init__(self, posicao):
        super().__init__("Tabela Q (matriz estado x ação)", (6.4, 7.8), posicao, layout=None)
        # posições fixas: título, legenda e tabela nunca se sobrepõem
        self.titulo = self.fig.text(0.5, 0.982, "", ha="center", va="top",
                                    fontsize=11, weight="bold")
        self.fig.text(0.5, 0.945, "amarelo = estado atual  ·  verde = melhor ação  ·  "
                                  "contorno vermelho = ação atualizada agora",
                      ha="center", va="top", fontsize=8.5, color="0.3")
        ax = self.fig.add_axes((0.03, 0.015, 0.94, 0.9))
        ax.axis("off")
        vazio = [[""] * 4 for _ in range(self.LINHAS)]
        self.tab = ax.table(cellText=vazio, colLabels=self.COLUNAS, cellLoc="center",
                            colWidths=[0.34, 0.22, 0.28, 0.16], bbox=(0, 0, 1, 1))
        self.tab.auto_set_font_size(False)
        self.tab.set_fontsize(9.5)
        for j in range(4):
            self.tab[0, j].set_facecolor("#dddddd")
            self.tab[0, j].get_text().set_weight("bold")

    def atualizar(self, Q, visitas, pontos, estado, acao, titulo):
        n_por_estado = visitas.sum(axis=3)
        visitados = [tuple(int(x) for x in e) for e in np.argwhere(n_por_estado > 0)]  # ordem: dx, dy, vy
        self.titulo.set_text(f"Tabela Q: {len(visitados)} estados visitados de {N_ESTADOS}")
        if not visitados:
            return

        if estado is not None and estado in visitados:
            # janela de linhas centrada no estado atual
            i = visitados.index(estado)
            ini = max(0, min(i - self.LINHAS // 2, len(visitados) - self.LINHAS))
            linhas = visitados[ini:ini + self.LINHAS]
        else:
            # sem estado atual: os estados mais visitados
            linhas = sorted(visitados, key=lambda e: -n_por_estado[e])[:self.LINHAS]
            linhas.sort()

        for r in range(self.LINHAS):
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


# ----------------------------------------------------------------------------
# Processo dos gráficos
# ----------------------------------------------------------------------------
def criar_janelas(saidas):
    """Cria só as janelas escolhidas. Posições pensadas para uma tela de 1920x1080
    (o jogo fica em (10, 40)); as janelas podem ser movidas à vontade."""
    janelas = []
    if saidas.get("mapas"):
        janelas.append(MapasQ((320, 30)))
    if saidas.get("q_atual"):
        janelas.append(QEstadoAtual((320, 560)))
    if saidas.get("curva"):
        janelas.append(CurvaAprendizado((790, 560)))
    if saidas.get("tabela"):
        janelas.append(TabelaQ((1290, 30)))
    for j in janelas:
        j.finalizar()
    return janelas


def processar_eventos(janelas):
    """Deixa as janelas responderem (mover, redimensionar, zoom) e desenha o que estiver pendente."""
    for j in janelas:
        if j.aberta():
            j.fig.canvas.flush_events()


def _processo_graficos(fila, saidas, intervalo):
    """Laço do processo dos gráficos: recebe a tabela Q mais recente e redesenha."""
    plt.ion()
    janelas = criar_janelas(saidas)
    pai = mp.parent_process()
    dados, pendentes, fim = None, set(), False

    while not fim:
        # pega a mensagem MAIS RECENTE da fila (as antigas são descartadas)
        try:
            msg = fila.get(timeout=0.03)
            while True:
                if msg is None:            # o algoritmo terminou
                    fim = True
                    break
                dados, pendentes = msg, set(janelas)
                msg = fila.get_nowait()
        except queue.Empty:
            pass

        if dados is not None and pendentes:
            agora = time.perf_counter()
            for j in list(pendentes):
                if not j.aberta():
                    pendentes.discard(j)
                elif fim or agora - j.ultima >= max(intervalo, j.intervalo_minimo):
                    j.atualizar(*dados)
                    j.fig.canvas.draw_idle()
                    j.ultima = agora
                    pendentes.discard(j)
        processar_eventos(janelas)

        if pai is not None and not pai.is_alive():
            return                         # o algoritmo foi interrompido (botão "Parar")

    # Fim do algoritmo: mantém as janelas abertas até o usuário fechá-las
    # (ou até o processo principal ser interrompido).
    # Backends sem janela (ex.: Agg) não têm o que manter aberto.
    if plt.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        return
    while any(j.aberta() for j in janelas):
        if pai is not None and not pai.is_alive():
            return
        processar_eventos(janelas)
        time.sleep(0.03)


class Visualizacao:
    """Lado do algoritmo: inicia o processo dos gráficos e envia a tabela Q para ele.

    atualizar() nunca espera desenho nenhum: se o processo dos gráficos estiver ocupado,
    a mensagem é simplesmente descartada (a próxima traz dados mais novos).
    """

    def __init__(self, mapas=True, q_atual=True, curva=True, tabela=True, intervalo=0.3):
        self.saidas = dict(mapas=mapas, q_atual=q_atual, curva=curva, tabela=tabela)
        self.ativa = any(self.saidas.values())
        self.processo = None
        self._ultimo_envio = -np.inf
        self._envio_min = min(0.1, intervalo / 2)   # no máximo ~10 envios por segundo
        if self.ativa:
            # "fork" no Linux (rápido); "spawn" no Windows/macOS
            ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
            self.fila = ctx.Queue(maxsize=3)
            self.processo = ctx.Process(target=_processo_graficos, name="graficos",
                                        args=(self.fila, self.saidas, intervalo))
            self.processo.start()

    def __bool__(self):
        return self.ativa

    def atualizar(self, Q, visitas, pontos, estado=None, acao=None, titulo="", forcar=False):
        if not self.ativa:
            return
        agora = time.perf_counter()
        if not forcar and agora - self._ultimo_envio < self._envio_min:
            return
        # cópias: a fila envia os dados em segundo plano, e Q continua mudando
        msg = (Q.copy(), visitas.copy(), np.array(pontos, dtype=np.int64), estado, acao, titulo)
        try:
            if forcar:
                self.fila.put(msg, timeout=1.0)
            else:
                self.fila.put_nowait(msg)
            self._ultimo_envio = agora
        except queue.Full:
            pass

    def encerrar(self):
        """Avisa o processo dos gráficos que acabou e espera o usuário fechar as janelas."""
        if not self.processo:
            return
        while self.processo.is_alive():
            try:
                self.fila.put(None, timeout=0.5)
                print("Feche as janelas dos gráficos para encerrar.")
                break
            except queue.Full:
                continue   # o processo dos gráficos ainda está esvaziando a fila
        self.processo.join()
