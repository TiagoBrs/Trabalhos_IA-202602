# -*- coding: utf-8 -*-
"""
Rede Neural MLP (Perceptron de Múltiplas Camadas) aplicada ao dataset
"Hungarian Chickenpox Cases" (UCI Machine Learning Repository, id=580).

Casos semanais de catapora (varicela) notificados nos 20 condados da Hungria
entre 2005 e 2015 (série temporal, 522 semanas, sem valores ausentes).

Tarefa: REGRESSÃO / previsão de série temporal.
    Prever o número total de casos no PAÍS na próxima semana (nation level
    case count prediction) a partir dos casos das semanas anteriores.

Treinamento e validação: Hold-out (split) com 70% dos dados para treino e
30% para teste. Por se tratar de série temporal, a divisão é feita em ordem
cronológica (shuffle=False): o modelo treina com o passado e é testado no
futuro, sem "espiar" semanas posteriores.

Métricas: MAE, MSE, RMSE, MAPE e R².

Alunos: Tiago Barbosa e Vitor Kawan
"""

import io
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# Arquivos de saída (gráficos e CSVs) ficam na mesma pasta deste script
PASTA_SAIDA = Path(__file__).resolve().parent

URL_DATASET = "https://archive.ics.uci.edu/static/public/580/hungarian+chickenpox+cases.zip"

N_LAGS = 4            # quantas semanas anteriores entram como entrada da rede
PROPORCAO_TESTE = 0.3  # 70% treino / 30% teste
SEMENTE = 42

# Cores dos gráficos
COR_REAL = "#2a78d6"      # azul    -> valores reais
COR_MLP = "#eb6834"       # laranja -> previsão da MLP
COR_BASELINE = "#8a8984"  # cinza   -> baseline ingênuo
COR_TESTE = "#1baf7a"     # verde   -> região de teste
COR_TEXTO = "#52514e"

plt.rcParams.update({
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": COR_TEXTO,
    "axes.titleweight": "bold",
    "xtick.color": COR_TEXTO,
    "ytick.color": COR_TEXTO,
    "grid.color": "#e4e3de",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 1. CARREGAMENTO DA BASE DE DADOS
# ============================================================
# Esta base não está disponível pelo pacote "ucimlrepo", então o ZIP
# é baixado direto do repositório da UCI e lido em memória.

with urllib.request.urlopen(URL_DATASET) as resposta:
    arquivo_zip = zipfile.ZipFile(io.BytesIO(resposta.read()))

catapora = pd.read_csv(arquivo_zip.open("hungary_chickenpox.csv"))
catapora["Date"] = pd.to_datetime(catapora["Date"], format="%d/%m/%Y")

condados = [coluna for coluna in catapora.columns if coluna != "Date"]

print("Dimensão da base:", catapora.shape)
print(f"Período: {catapora['Date'].min().date()} até {catapora['Date'].max().date()}")
print(f"Condados ({len(condados)}): {', '.join(condados)}")
print("\nPrimeiras linhas:")
print(catapora.head())

print("\nValores ausentes na base:", catapora.isna().sum().sum())


# ============================================================
# 2. TRATAMENTO DOS DADOS
# ============================================================
# Série alvo: total de casos no país = soma dos 20 condados.

catapora["TOTAL"] = catapora[condados].sum(axis=1)

print("\nEstatísticas do total semanal de casos no país:")
print(catapora["TOTAL"].describe().round(2))

print("\nCondados com mais casos no período:")
print(catapora[condados].sum().sort_values(ascending=False).head(5))


# ============================================================
# 3. CONSTRUÇÃO DAS ENTRADAS (JANELA DESLIZANTE)
# ============================================================
# Para prever a semana t, a rede recebe:
#   - o total de casos nas semanas t-1, t-2, ..., t-N_LAGS (defasagens);
#   - a semana do ano codificada em seno/cosseno, para a rede perceber a
#     sazonalidade (a catapora tem pico no inverno/primavera e queda no verão).
#     O seno/cosseno faz a semana 52 ficar "perto" da semana 1.

entradas = pd.DataFrame(index=catapora.index)

for lag in range(1, N_LAGS + 1):
    entradas[f"total_t-{lag}"] = catapora["TOTAL"].shift(lag)

semana_do_ano = catapora["Date"].dt.isocalendar().week.astype(float)
entradas["semana_sen"] = np.sin(2 * np.pi * semana_do_ano / 52)
entradas["semana_cos"] = np.cos(2 * np.pi * semana_do_ano / 52)

# As primeiras N_LAGS semanas não têm histórico suficiente e são descartadas
linhas_validas = entradas.notna().all(axis=1)

x = entradas[linhas_validas]
y = catapora.loc[linhas_validas, "TOTAL"]
datas = catapora.loc[linhas_validas, "Date"]

print(f"\nEntradas da rede ({x.shape[1]}): {list(x.columns)}")
print("Amostras disponíveis:", len(x))


# ============================================================
# 4. DIVISÃO HOLD-OUT (70% TREINO / 30% TESTE)
# ============================================================

x_train, x_test, y_train, y_test, datas_train, datas_test = train_test_split(
    x, y, datas,
    test_size=PROPORCAO_TESTE,
    shuffle=False  # mantém a ordem cronológica
)

print(f"\nTreino: {len(x_train)} semanas "
      f"({datas_train.min().date()} a {datas_train.max().date()})")
print(f"Teste:  {len(x_test)} semanas "
      f"({datas_test.min().date()} a {datas_test.max().date()})")


# ============================================================
# 5. PADRONIZAÇÃO DOS DADOS
# ============================================================
# O StandardScaler é ajustado SOMENTE no treino e depois aplicado no teste.
# A saída (y) também é padronizada, o que ajuda a MLP a convergir;
# as previsões são convertidas de volta para número de casos no final.

scaler_x = StandardScaler()
x_train_norm = scaler_x.fit_transform(x_train)
x_test_norm = scaler_x.transform(x_test)

scaler_y = StandardScaler()
y_train_norm = scaler_y.fit_transform(y_train.to_numpy().reshape(-1, 1)).ravel()


# ============================================================
# 6. TREINAMENTO DA REDE MLP
# ============================================================

mlp = MLPRegressor(
    hidden_layer_sizes=(32,),   # uma camada oculta com 32 neurônios
    activation="relu",          # função de ativação ReLU
    solver="adam",              # otimizador Adam
    alpha=0.001,                # regularização L2
    learning_rate_init=0.001,   # taxa de aprendizado inicial
    max_iter=2000,              # número máximo de épocas
    early_stopping=True,        # separa 15% do treino para validação interna
    validation_fraction=0.15,
    n_iter_no_change=50,        # para se a validação não melhorar em 50 épocas
    random_state=SEMENTE        # reprodutibilidade
)

mlp.fit(x_train_norm, y_train_norm)

print("\n===========\nMLP")
print("Arquitetura: "
      f"{x.shape[1]} entradas -> {mlp.hidden_layer_sizes} ocultos -> 1 saída")
print(f"Épocas executadas: {mlp.n_iter_}")
print(f"Perda final no treino (MSE/2 padronizado): {mlp.loss_:.4f}")
print(f"Melhor R² na validação interna: {mlp.best_validation_score_:.4f}")


# ============================================================
# 7. PREVISÃO NO CONJUNTO DE TESTE
# ============================================================

y_prev_norm = mlp.predict(x_test_norm)
y_prev = scaler_y.inverse_transform(y_prev_norm.reshape(-1, 1)).ravel()
y_prev = np.clip(y_prev, 0, None)  # número de casos não pode ser negativo

# Baseline ingênuo (persistência): "a próxima semana será igual à atual".
# Serve de referência: a MLP só é útil se superar esse modelo trivial.
y_baseline = x_test["total_t-1"].to_numpy()


# ============================================================
# 8. AVALIAÇÃO DO MODELO
# ============================================================

def calcular_metricas(y_real, y_previsto):
    mse = mean_squared_error(y_real, y_previsto)
    return {
        "MAE": mean_absolute_error(y_real, y_previsto),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAPE (%)": mean_absolute_percentage_error(y_real, y_previsto) * 100,
        "R2": r2_score(y_real, y_previsto),
    }


metricas = pd.DataFrame({
    "MLP": calcular_metricas(y_test, y_prev),
    "Baseline (semana anterior)": calcular_metricas(y_test, y_baseline),
})

print("\nMétricas no conjunto de teste:")
print(metricas.round(4))

m = metricas["MLP"]
print(f"\nErro médio absoluto (MAE): {m['MAE']:.2f} casos por semana")
print(f"Erro quadrático médio (MSE): {m['MSE']:.2f}")
print(f"Raiz do erro quadrático médio (RMSE): {m['RMSE']:.2f} casos")
print(f"Erro percentual absoluto médio (MAPE): {m['MAPE (%)']:.2f}%")
print(f"Coeficiente de determinação (R²): {m['R2']:.4f}")

ganho_mae = (1 - m["MAE"] / metricas.loc["MAE", "Baseline (semana anterior)"]) * 100
print(f"\nA MLP reduziu o MAE em {ganho_mae:.1f}% em relação ao baseline.")
print("Obs.: o MAPE fica alto (para os dois modelos) porque no verão há semanas")
print("      com poucos casos; um erro pequeno em número absoluto vira um erro")
print("      percentual grande. Por isso MAE, RMSE e R² são mais representativos aqui.")

metricas.to_csv(PASTA_SAIDA / "metricas_catapora.csv")

df_previsoes = pd.DataFrame({
    "data": datas_test.dt.date.to_numpy(),
    "casos_reais": y_test.to_numpy(),
    "previsao_mlp": y_prev.round(1),
    "previsao_baseline": y_baseline,
    "erro_mlp": (y_test.to_numpy() - y_prev).round(1),
})
df_previsoes.to_csv(PASTA_SAIDA / "previsoes_teste_catapora.csv", index=False)

print("\nAlgumas previsões do conjunto de teste:")
print(df_previsoes.head(10).to_string(index=False))


# ============================================================
# 9. GRÁFICO: SÉRIE TEMPORAL E DIVISÃO TREINO/TESTE
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(catapora["Date"], catapora["TOTAL"], color=COR_REAL, linewidth=1.5,
        label="Casos semanais (Hungria)")
ax.axvspan(datas_test.min(), datas_test.max(), color=COR_TESTE, alpha=0.12,
           label=f"Teste ({int(PROPORCAO_TESTE * 100)}%)")
ax.axvline(datas_test.min(), color=COR_TESTE, linestyle="--", linewidth=1.5)

ax.set_xlabel("Data")
ax.set_ylabel("Casos notificados")
ax.set_title("Casos semanais de catapora na Hungria (2005–2014) e divisão hold-out 70/30")
ax.grid(True)
ax.legend(loc="upper right")
plt.savefig(PASTA_SAIDA / "catapora_serie_temporal.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 10. GRÁFICO: SAZONALIDADE (CASOS POR MÊS)
# ============================================================

nomes_meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
               "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
mes = catapora["Date"].dt.month
casos_por_mes = [catapora.loc[mes == i, "TOTAL"] for i in range(1, 13)]

fig, ax = plt.subplots(figsize=(11, 5))

ax.boxplot(
    casos_por_mes,
    tick_labels=nomes_meses,
    patch_artist=True,
    boxprops=dict(facecolor=COR_REAL, alpha=0.35, edgecolor=COR_REAL),
    medianprops=dict(color=COR_MLP, linewidth=2),
    whiskerprops=dict(color=COR_REAL),
    capprops=dict(color=COR_REAL),
    flierprops=dict(marker="o", markerfacecolor=COR_REAL, markeredgecolor="white",
                    markersize=7, alpha=0.7),
)

ax.set_xlabel("Mês")
ax.set_ylabel("Casos semanais no país")
ax.set_title("Sazonalidade da catapora: distribuição dos casos semanais por mês")
ax.grid(True, axis="y")
plt.savefig(PASTA_SAIDA / "catapora_sazonalidade.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 11. GRÁFICO: CURVA DE APRENDIZADO DA MLP
# ============================================================

epocas = np.arange(1, mlp.n_iter_ + 1)
melhor_epoca = int(np.argmax(mlp.validation_scores_)) + 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(epocas, mlp.loss_curve_, color=COR_REAL, linewidth=2)
ax1.set_xlabel("Época")
ax1.set_ylabel("Perda (MSE / 2, dados padronizados)")
ax1.set_title("Perda no treino ao longo das épocas")
ax1.grid(True)

ax2.plot(epocas, mlp.validation_scores_, color=COR_MLP, linewidth=2)
ax2.scatter(melhor_epoca, mlp.best_validation_score_, s=120, color=COR_MLP,
            edgecolors="white", linewidths=2, zorder=3,
            label=f"Melhor época = {melhor_epoca} (R² = {mlp.best_validation_score_:.3f})")
ax2.set_xlabel("Época")
ax2.set_ylabel("R² na validação interna")
ax2.set_title("Desempenho na validação (early stopping)")
ax2.grid(True)
ax2.legend(loc="lower right")

plt.tight_layout()
plt.savefig(PASTA_SAIDA / "catapora_curva_aprendizado.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 12. GRÁFICO: PREVISÃO x REAL NO PERÍODO DE TESTE
# ============================================================

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(datas_test, y_test, color=COR_REAL, linewidth=2, label="Real")
ax.plot(datas_test, y_prev, color=COR_MLP, linewidth=2, label="Previsão MLP")
ax.plot(datas_test, y_baseline, color=COR_BASELINE, linewidth=1.2, linestyle="--",
        label="Baseline (semana anterior)")

ax.set_xlabel("Data")
ax.set_ylabel("Casos notificados")
ax.set_title(f"Previsão da próxima semana no conjunto de teste | "
             f"MLP: MAE = {m['MAE']:.1f}, R² = {m['R2']:.3f}")
ax.grid(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
plt.savefig(PASTA_SAIDA / "catapora_previsao_teste.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 13. GRÁFICO: DISPERSÃO REAL x PREVISTO
# ============================================================

limite = max(y_test.max(), y_prev.max()) * 1.05

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(y_test, y_prev, s=40, color=COR_MLP, alpha=0.75,
           edgecolors="white", linewidths=1, label="Semanas de teste")
ax.plot([0, limite], [0, limite], color=COR_TEXTO, linestyle="--", linewidth=1.5,
        label="Previsão perfeita (y = x)")

ax.set_xlim(0, limite)
ax.set_ylim(0, limite)
ax.set_xlabel("Casos reais")
ax.set_ylabel("Casos previstos pela MLP")
ax.set_title(f"Real x Previsto (R² = {m['R2']:.3f})")
ax.grid(True)
ax.legend(loc="upper left")
plt.savefig(PASTA_SAIDA / "catapora_real_vs_previsto.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 14. GRÁFICO: ANÁLISE DOS RESÍDUOS (ERROS)
# ============================================================

residuos = y_test.to_numpy() - y_prev

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.hist(residuos, bins=25, color=COR_MLP, alpha=0.8, edgecolor="white")
ax1.axvline(0, color=COR_TEXTO, linestyle="--", linewidth=1.5)
ax1.set_xlabel("Resíduo (real − previsto)")
ax1.set_ylabel("Frequência")
ax1.set_title(f"Distribuição dos resíduos (média = {residuos.mean():.1f})")
ax1.grid(True, axis="y")

ax2.bar(datas_test, residuos, width=5, color=COR_MLP)
ax2.axhline(0, color=COR_TEXTO, linewidth=1)
ax2.set_xlabel("Data")
ax2.set_ylabel("Resíduo (real − previsto)")
ax2.set_title("Resíduos ao longo do período de teste")
ax2.grid(True, axis="y")

plt.tight_layout()
plt.savefig(PASTA_SAIDA / "catapora_residuos.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 15. GRÁFICO: COMPARAÇÃO DAS MÉTRICAS (MLP x BASELINE)
# ============================================================
# Cada métrica tem escala diferente, então cada uma ganha seu próprio painel.

nomes_metricas = ["MAE", "MSE", "RMSE", "MAPE (%)", "R2"]
modelos = ["MLP", "Baseline (semana anterior)"]
cores_modelos = [COR_MLP, COR_BASELINE]

fig, eixos = plt.subplots(1, len(nomes_metricas), figsize=(16, 4.5))

for ax, nome in zip(eixos, nomes_metricas):
    valores = [metricas.loc[nome, modelo] for modelo in modelos]
    barras = ax.bar(["MLP", "Baseline"], valores, color=cores_modelos, width=0.6)
    ax.bar_label(barras, fmt="%.3f" if nome == "R2" else "%.1f", padding=3,
                 color=COR_TEXTO)
    ax.set_title(nome + (" (maior = melhor)" if nome == "R2" else " (menor = melhor)"),
                 fontsize=10)
    ax.margins(y=0.15)
    ax.grid(True, axis="y")

fig.suptitle("Métricas no conjunto de teste: MLP x Baseline", fontweight="bold")
plt.tight_layout()
plt.savefig(PASTA_SAIDA / "catapora_metricas.png", dpi=150, bbox_inches="tight")
plt.show()
