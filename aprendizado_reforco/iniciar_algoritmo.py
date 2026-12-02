"""
Tela inicial do Q-learning no Flappy Bird.

Configure os parâmetros principais, escolha quais saídas quer ver (animação do jogo,
tabela Q, mapas, Q do estado atual, curva de aprendizado) e clique em "Iniciar".

O algoritmo (flappy.py) roda em um processo separado: esta tela continua respondendo,
mostra o que o algoritmo imprime e permite parar a execução a qualquer momento.

Uso:
    python iniciar_algoritmo.py
"""

import queue
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from parametros import Execucao, Parametros

PASTA = Path(__file__).resolve().parent
SCRIPT = PASTA / "flappy.py"
ARQUIVO_QTABLE = PASTA / "qtable_flappy.npy"

# (campo, rótulo, tipo, mínimo, máximo, dica)
CAMPOS_TREINO = [
    ("episodios", "Episódios de treino", int, 1, None, "quantas partidas o agente joga para aprender"),
    ("alpha", "α - taxa de aprendizado", float, 0.0, 1.0, "quanto cada experiência altera Q (0 a 1)"),
    ("gamma", "γ - fator de desconto", float, 0.0, 1.0, "peso das recompensas futuras (0 a 1)"),
    ("epsilon", "ε - exploração inicial", float, 0.0, 1.0, "chance de escolher uma ação aleatória"),
    ("epsilon_decay", "Decaimento de ε", float, 0.0, 1.0, "ε é multiplicado por este valor a cada episódio"),
    ("recompensa_morte", "Recompensa ao morrer", float, None, 0.0, "punição quando o pássaro bate"),
    ("limite_pontos", "Limite de canos por episódio", int, 1, None, "encerra o episódio de treino ao chegar nele"),
]
CAMPOS_EXIBICAO = [
    ("mostrar_cada", "Mostrar 1 partida a cada N episódios", int, 0, None, "0 = treinar sem mostrar o jogo"),
    ("fps", "Velocidade do jogo (FPS)", int, 1, 1000, "maior = partidas exibidas mais rápidas"),
    ("partidas", "Partidas de demonstração", int, 0, None, "jogadas com a política final, sem aprender"),
    ("intervalo_graficos", "Atualizar gráficos a cada (s)", float, 0.05, None, "menor = gráficos mais fluidos (usa mais CPU)"),
]
# (chave, rótulo, opção de linha de comando para DESLIGAR a saída)
SAIDAS = [
    ("animacao", "Animação do jogo (pygame)", "--sem-animacao"),
    ("tabela", "Tabela Q (valores numéricos ao vivo)", "--sem-tabela"),
    ("mapas", "Mapas de valor e política", "--sem-mapas"),
    ("q_atual", "Q do estado atual (barras)", "--sem-q-atual"),
    ("curva", "Curva de aprendizado", "--sem-curva"),
    ("csv", "Exportar tabela Q em CSV", "--sem-csv"),
]


class TelaInicial(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Q-learning - Flappy Bird")
        self.resizable(True, True)
        self.minsize(640, 600)

        self.processo = None
        self.fila = queue.Queue()
        self.vars = {}
        self.entradas_treino = []

        self._montar()
        self.restaurar_padroes()
        self.protocol("WM_DELETE_WINDOW", self.fechar)
        self.after(100, self._ler_saida)

    # ------------------------------------------------------------------ interface
    def _montar(self):
        estilo = ttk.Style(self)
        estilo.configure("Titulo.TLabel", font=("TkDefaultFont", 15, "bold"))
        estilo.configure("Dica.TLabel", foreground="gray40")

        raiz = ttk.Frame(self, padding=12)
        raiz.pack(fill="both", expand=True)
        raiz.columnconfigure(0, weight=1)
        raiz.columnconfigure(1, weight=1)

        ttk.Label(raiz, text="Q-learning tabular - Flappy Bird", style="Titulo.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(raiz, text="Configure os parâmetros, escolha as saídas e clique em Iniciar.",
                  style="Dica.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 8))

        # Modo
        modo = ttk.LabelFrame(raiz, text="Modo", padding=8)
        modo.grid(row=2, column=0, columnspan=2, sticky="ew", pady=4)
        self.vars["modo"] = tk.StringVar(value="treinar")
        ttk.Radiobutton(modo, text="Treinar uma nova tabela Q", value="treinar",
                        variable=self.vars["modo"], command=self._atualizar_modo).pack(side="left")
        self.radio_carregar = ttk.Radiobutton(
            modo, text=f"Carregar tabela salva ({ARQUIVO_QTABLE.name})", value="carregar",
            variable=self.vars["modo"], command=self._atualizar_modo)
        self.radio_carregar.pack(side="left", padx=16)

        # Parâmetros
        treino = ttk.LabelFrame(raiz, text="Parâmetros do treino", padding=8)
        treino.grid(row=3, column=0, sticky="nsew", pady=4, padx=(0, 4))
        self.entradas_treino = self._campos(treino, CAMPOS_TREINO)

        exibicao = ttk.LabelFrame(raiz, text="Exibição", padding=8)
        exibicao.grid(row=3, column=1, sticky="nsew", pady=4, padx=(4, 0))
        self._campos(exibicao, CAMPOS_EXIBICAO)

        # Saídas
        saidas = ttk.LabelFrame(raiz, text="Saídas", padding=8)
        saidas.grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
        for i, (chave, rotulo, _) in enumerate(SAIDAS):
            self.vars[chave] = tk.BooleanVar(value=True)
            ttk.Checkbutton(saidas, text=rotulo, variable=self.vars[chave]).grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, 24), pady=1)
        botoes_saida = ttk.Frame(saidas)
        botoes_saida.grid(row=0, column=2, rowspan=3, sticky="ne", padx=(12, 0))
        ttk.Button(botoes_saida, text="Marcar todas",
                   command=lambda: self._marcar_saidas(True)).pack(fill="x")
        ttk.Button(botoes_saida, text="Desmarcar todas",
                   command=lambda: self._marcar_saidas(False)).pack(fill="x", pady=(4, 0))
        saidas.columnconfigure(2, weight=1)

        # Botões principais
        barra = ttk.Frame(raiz)
        barra.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 4))
        self.bt_iniciar = ttk.Button(barra, text="▶ Iniciar", command=self.iniciar)
        self.bt_iniciar.pack(side="left")
        self.bt_parar = ttk.Button(barra, text="■ Parar", command=self.parar, state="disabled")
        self.bt_parar.pack(side="left", padx=6)
        ttk.Button(barra, text="Restaurar padrões", command=self.restaurar_padroes).pack(side="right")
        self.status = ttk.Label(barra, text="Pronto.", style="Dica.TLabel")
        self.status.pack(side="left", padx=12)

        # Saída do algoritmo
        log = ttk.LabelFrame(raiz, text="Saída do algoritmo", padding=4)
        log.grid(row=6, column=0, columnspan=2, sticky="nsew", pady=4)
        raiz.rowconfigure(6, weight=1)
        self.log = ScrolledText(log, height=10, font=("TkFixedFont", 9), state="disabled")
        self.log.pack(fill="both", expand=True)

        self._atualizar_disponibilidade_carregar()

    def _campos(self, pai, campos):
        entradas = []
        pai.columnconfigure(1, weight=1)
        for i, (chave, rotulo, _tipo, _mn, _mx, dica) in enumerate(campos):
            self.vars[chave] = tk.StringVar()
            ttk.Label(pai, text=rotulo).grid(row=2 * i, column=0, sticky="w", pady=(4, 0))
            e = ttk.Entry(pai, textvariable=self.vars[chave], width=10, justify="right")
            e.grid(row=2 * i, column=1, sticky="e", pady=(4, 0))
            ttk.Label(pai, text=dica, style="Dica.TLabel", font=("TkDefaultFont", 8)).grid(
                row=2 * i + 1, column=0, columnspan=2, sticky="w")
            entradas.append(e)
        return entradas

    def _marcar_saidas(self, valor):
        for chave, _, _ in SAIDAS:
            self.vars[chave].set(valor)

    def _atualizar_disponibilidade_carregar(self):
        existe = ARQUIVO_QTABLE.exists()
        self.radio_carregar.configure(state="normal" if existe else "disabled")
        if not existe and self.vars["modo"].get() == "carregar":
            self.vars["modo"].set("treinar")
        self._atualizar_modo()

    def _atualizar_modo(self):
        # Ao carregar uma tabela pronta não há treino: os parâmetros de treino ficam desativados
        estado = "disabled" if self.vars["modo"].get() == "carregar" else "normal"
        for e in self.entradas_treino:
            e.configure(state=estado)

    def restaurar_padroes(self):
        for chave, valor in {**asdict(Parametros()), **asdict(Execucao())}.items():
            if chave in self.vars:
                self.vars[chave].set(str(valor))
        self._marcar_saidas(True)

    # ------------------------------------------------------------------ execução
    def _validar(self):
        """Lê e confere os campos. Devolve a lista de argumentos ou None se houver erro."""
        args = []
        carregar = self.vars["modo"].get() == "carregar"
        campos = CAMPOS_EXIBICAO + ([] if carregar else CAMPOS_TREINO)
        for chave, rotulo, tipo, mn, mx, _ in campos:
            texto = self.vars[chave].get().strip().replace(",", ".")
            try:
                valor = tipo(texto)
            except ValueError:
                messagebox.showerror("Valor inválido", f"“{rotulo}” precisa ser um número "
                                     f"{'inteiro' if tipo is int else 'real'}.")
                return None
            if (mn is not None and valor < mn) or (mx is not None and valor > mx):
                faixa = f"entre {mn} e {mx}" if mn is not None and mx is not None else \
                        f"≥ {mn}" if mn is not None else f"≤ {mx}"
                messagebox.showerror("Valor fora da faixa", f"“{rotulo}” deve ser {faixa}.")
                return None
            args += ["--" + chave.replace("_", "-"), str(valor)]

        if carregar:
            args.append("--carregar")
        for chave, _, opcao in SAIDAS:
            if not self.vars[chave].get():
                args.append(opcao)
        return args

    def iniciar(self):
        if self.processo and self.processo.poll() is None:
            return
        args = self._validar()
        if args is None:
            return

        comando = [sys.executable, "-u", str(SCRIPT)] + args
        self._limpar_log()
        self._escrever("$ python flappy.py " + " ".join(args) + "\n\n")
        try:
            self.processo = subprocess.Popen(comando, cwd=PASTA, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as erro:
            messagebox.showerror("Erro ao iniciar", str(erro))
            return
        threading.Thread(target=self._ler_processo, args=(self.processo,), daemon=True).start()
        self.bt_iniciar.configure(state="disabled")
        self.bt_parar.configure(state="normal")
        self.status.configure(text="Executando...")

    def _ler_processo(self, processo):
        # roda numa thread: só coloca as linhas na fila; quem mexe na interface é _ler_saida
        for linha in processo.stdout:
            self.fila.put(linha)
        processo.wait()
        self.fila.put(None)  # sinal de fim

    def _ler_saida(self):
        try:
            while True:
                linha = self.fila.get_nowait()
                if linha is None:
                    self._terminou()
                else:
                    self._escrever(linha)
        except queue.Empty:
            pass
        self.after(100, self._ler_saida)

    def _terminou(self):
        codigo = self.processo.returncode if self.processo else 0
        if codigo == 0:
            self._escrever("\n[execução concluída]\n")
            self.status.configure(text="Concluído.")
        else:
            self._escrever(f"\n[execução encerrada - código {codigo}]\n")
            self.status.configure(text="Encerrado.")
        self.bt_iniciar.configure(state="normal")
        self.bt_parar.configure(state="disabled")
        self._atualizar_disponibilidade_carregar()

    def parar(self):
        if self.processo and self.processo.poll() is None:
            self.status.configure(text="Parando...")
            self.processo.terminate()
            # se não encerrar em 2 s, força
            self.after(2000, lambda p=self.processo: p.poll() is None and p.kill())

    def fechar(self):
        if self.processo and self.processo.poll() is None:
            if not messagebox.askyesno("Sair", "O algoritmo ainda está rodando. Parar e sair?"):
                return
            self.processo.terminate()
        self.destroy()

    # ------------------------------------------------------------------ log
    def _escrever(self, texto):
        self.log.configure(state="normal")
        self.log.insert("end", texto)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _limpar_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")


if __name__ == "__main__":
    TelaInicial().mainloop()
