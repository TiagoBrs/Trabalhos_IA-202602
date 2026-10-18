# -*- coding: utf-8 -*-
"""
K-Means aplicado ao dataset "Individual Household Electric Power Consumption"
(UCI Machine Learning Repository, id=235).

Medições de consumo elétrico de uma residência em Sceaux (França), feitas a
cada minuto entre dezembro de 2006 e novembro de 2010.

Perguntas investigadas:
1. As medições de consumo podem ser agrupadas em perfis de uso de energia?
2. Esses agrupamentos apresentam correspondência com o período do dia?

"""

from ucimlrepo import fetch_ucirepo
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)


TAMANHO_AMOSTRA = 10000


# ============================================================
# 1. CARREGAMENTO DA BASE DE DADOS
# ============================================================

energia = fetch_ucirepo(id=235)

X = energia.data.features

print("Dimensão da base:", X.shape)
print("\nPrimeiras linhas:")
print(X.head())


# ============================================================
# 2. TRATAMENTO DOS DADOS
# ============================================================


colunas_numericas = [
    "Global_active_power",    # potência ativa (kW)
    "Global_reactive_power",  # potência reativa (kW)
    "Voltage",                # tensão (V)
    "Global_intensity",       # corrente (A)
    "Sub_metering_1",         # cozinha (Wh)
    "Sub_metering_2",         # lavanderia (Wh)
    "Sub_metering_3"          # aquecedor de água e ar-condicionado (Wh)
]


df = X.copy()
df[colunas_numericas] = df[colunas_numericas].apply(pd.to_numeric, errors="coerce")

print("\nValores ausentes por coluna:")
print(df[colunas_numericas].isna().sum())

df = df.dropna(subset=colunas_numericas)

print("\nMedições completas:", len(df))

df = df.sample(n=TAMANHO_AMOSTRA, random_state=42).reset_index(drop=True)

print(f"Medições na amostra usada no K-Means: {len(df)}")


df_final = df[colunas_numericas]

print("\nBase usada no agrupamento:", df_final.shape)
print(df_final.describe().round(2))


# ============================================================
# 3. PADRONIZAÇÃO DOS DADOS
# ============================================================


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_final)


# ============================================================
# 4. ESCOLHA DO MELHOR K COM O COEFICIENTE DE SILHUETA
# ============================================================

valores_k = range(2, 11)
silhuetas = []

best_k = None
best_score = -1

print("\nTeste de valores de k:\n")

for k in valores_k:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    silhuetas.append(score)

    print(f"k = {k:2d} | silhueta = {score:.4f}")

    if score > best_score:
        best_score = score
        best_k = k

print(f"\nMelhor k encontrado: {best_k}")
print(f"Melhor coeficiente de silhueta: {best_score:.4f}")


# ============================================================
# 5. GRÁFICO DO COEFICIENTE DE SILHUETA POR K
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(valores_k, silhuetas, marker="o")

plt.scatter(
    best_k,
    best_score,
    s=150,
    c="red",
    zorder=3,
    label=f"Melhor k = {best_k}"
)

plt.xlabel("Número de clusters (k)")
plt.ylabel("Coeficiente de silhueta")
plt.title("Coeficiente de silhueta para diferentes valores de k")
plt.xticks(list(valores_k))
plt.grid()
plt.legend()
plt.savefig("energia_silhueta_por_k.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 6. TREINAMENTO DO MODELO FINAL COM O MELHOR K
# ============================================================

kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X_scaled)

# Período do dia, derivado de Time (não participa do agrupamento)
ordem_periodos = ["Madrugada", "Manhã", "Tarde", "Noite"]

hora = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour

periodo = pd.cut(
    hora,
    bins=[0, 6, 12, 18, 24],
    labels=ordem_periodos,
    right=False
)

df_resultado = df.copy()
df_resultado["cluster"] = clusters
df_resultado["periodo"] = periodo

df_resultado.to_csv("clusters_energia.csv", index=False)

print("\nQuantidade de medições por cluster:")
print(df_resultado["cluster"].value_counts().sort_index())


# ============================================================
# 7. PERFIL MÉDIO DE CADA CLUSTER
# ============================================================

df_perfil = df_final.copy()
df_perfil["cluster"] = clusters

perfil_medio = df_perfil.groupby("cluster")[colunas_numericas].mean()

print("\nPerfil médio de cada cluster:")
print(perfil_medio.round(2).T)

# Nomeia cada cluster pelo circuito que mais consome nele.
# Se nenhum sub-medidor passa de 5 Wh por minuto, a casa está em repouso.
eventos_submedidores = {
    "Sub_metering_1": "Cozinha em uso",
    "Sub_metering_2": "Lavanderia em uso",
    "Sub_metering_3": "Aquecedor de água /\nar-condicionado"
}

nomes_clusters = {}

for cluster_id, linha in perfil_medio.iterrows():
    submedidores = linha[list(eventos_submedidores)]

    if submedidores.max() < 5:
        evento = "Casa em repouso"
    else:
        evento = eventos_submedidores[submedidores.idxmax()]

    nomes_clusters[cluster_id] = (
        f"Cluster {cluster_id}: {evento}\n"
        f"({linha['Global_active_power']:.2f} kW em média)"
    )

print("\nInterpretação dos clusters:")
for nome in nomes_clusters.values():
    print("-", nome.replace("\n", " "))


# ============================================================
# 8. REDUÇÃO DE DIMENSIONALIDADE COM PCA
# ============================================================

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

centroides_pca = pca.transform(kmeans_final.cluster_centers_)

print("\nVariância explicada pelos 3 componentes do PCA:")
print(pca.explained_variance_ratio_)
print("Soma da variância explicada:", pca.explained_variance_ratio_.sum())


# ============================================================
# 9. GRÁFICO 2D DOS CLUSTERS
# ============================================================


marcadores = ["o", "s", "^", "*"]

cores_clusters = plt.cm.viridis([i / max(best_k - 1, 1) for i in range(best_k)])

fig, ax = plt.subplots(figsize=(13, 9))

for cluster_id in range(best_k):
    for nome_periodo, marcador in zip(ordem_periodos, marcadores):
        filtro = ((clusters == cluster_id) & (periodo == nome_periodo)).to_numpy()

        ax.scatter(
            X_pca[filtro, 0],
            X_pca[filtro, 1],
            color=cores_clusters[cluster_id],
            marker=marcador,
            s=25,
            alpha=0.6
        )

ax.scatter(
    centroides_pca[:, 0],
    centroides_pca[:, 1],
    marker="X",
    s=300,
    c="red",
    edgecolors="black"
)

# Legenda 1: clusters (cores) e centroides
legenda_clusters = [
    plt.Line2D([], [], marker="o", linestyle="", color=cores_clusters[i],
               markersize=10, label=nomes_clusters[i])
    for i in range(best_k)
]
legenda_clusters.append(
    plt.Line2D([], [], marker="X", linestyle="", color="red",
               markeredgecolor="black", markersize=14, label="Centroides")
)

primeira_legenda = ax.legend(
    handles=legenda_clusters,
    title="K-Means",
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    labelspacing=1.0
)
ax.add_artist(primeira_legenda)

# Legenda 2: períodos do dia (marcadores)
rotulos_periodos = {
    "Madrugada": "Madrugada\n(0h às 6h)",
    "Manhã": "Manhã\n(6h às 12h)",
    "Tarde": "Tarde\n(12h às 18h)",
    "Noite": "Noite\n(18h às 24h)"
}

legenda_periodos = [
    plt.Line2D([], [], marker=marcador, linestyle="", color="gray",
               markersize=9, label=rotulos_periodos[nome_periodo])
    for nome_periodo, marcador in zip(ordem_periodos, marcadores)
]

ax.legend(
    handles=legenda_periodos,
    title="Período do dia",
    loc="upper left",
    bbox_to_anchor=(1.02, 0.45),
    labelspacing=1.0
)

ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title(f"Resultado do K-Means (k = {best_k}) | silhueta = {best_score:.4f}")
ax.grid()


fig.subplots_adjust(right=0.72)
plt.savefig("energia_clusters_pca_2d.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 10. GRÁFICO 3D DOS CLUSTERS
# ============================================================

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    X_pca[:, 2],
    c=clusters,
    cmap="viridis",
    s=10,
    alpha=0.7
)

ax.scatter(
    centroides_pca[:, 0],
    centroides_pca[:, 1],
    centroides_pca[:, 2],
    marker="X",
    s=250,
    c="red",
    edgecolors="black",
    label="Centroides"
)

ax.set_title("Visualização 3D dos clusters com PCA")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_zlabel("PCA 3")
ax.legend()
plt.savefig("energia_clusters_pca_3d.png", dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 11. COMPARAÇÃO DOS CLUSTERS COM O PERÍODO DO DIA
# ============================================================

tabela = pd.crosstab(
    df_resultado["cluster"],
    df_resultado["periodo"]
)[ordem_periodos]

tabela_percentual = tabela.div(tabela.sum(axis=1), axis=0) * 100

print("\nCluster x período do dia (quantidade):")
print(tabela)

print("\nCluster x período do dia (% dentro de cada cluster):")
print(tabela_percentual.round(1))

print("\nPeríodo predominante em cada cluster:")
for cluster_id in tabela.index:
    nome_periodo = tabela.loc[cluster_id].idxmax()
    pct = tabela_percentual.loc[cluster_id, nome_periodo]
    print(f"Cluster {cluster_id}: {nome_periodo} ({pct:.1f}% do cluster)")
