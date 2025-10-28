import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================
# 1. Leitura e preparação dos dados
# ============================

df = pd.read_excel("4EM.xlsx")

def to_float(col):
    """Converte strings com vírgula para float, ignorando erros."""
    return pd.to_numeric(col.astype(str).str.replace(',', '.'), errors='coerce')

# Converte e transforma em arrays NumPy
tempo = df.iloc[:, 0].to_numpy()
u = to_float(df.iloc[:, 1]).to_numpy()
y = to_float(df.iloc[:, 2]).to_numpy()

# Remove valores inválidos
mask_validos = np.isfinite(u) & np.isfinite(y)
u, y, tempo = u[mask_validos], y[mask_validos], tempo[mask_validos]

# ============================
# 2. Verificação da entrada
# ============================

if np.allclose(u, u[0]):
    print("⚠️ Aviso: A entrada é constante. Não é possível estimar os parâmetros B (entrada).")
    print("O modelo ARX precisa de variação em u(k) para funcionar corretamente.")
    print("O código vai continuar apenas para mostrar a estrutura geral.\n")

# ============================
# 3. Funções auxiliares
# ============================

def estima_arx(y, u, na, nb):
    N = len(y)
    phi, Y = [], []
    for k in range(max(na, nb), N):
        linha = [-y[k - i] for i in range(1, na + 1)] + [u[k - j] for j in range(1, nb + 1)]
        phi.append(linha)
        Y.append(y[k])
    phi, Y = np.array(phi), np.array(Y)

    # Evita erro se houver NaNs
    if np.any(~np.isfinite(phi)) or np.any(~np.isfinite(Y)):
        raise ValueError("Existem valores NaN ou infinitos nos dados.")

    # Estima parâmetros com pseudo-inversa estável
    theta = np.linalg.pinv(phi) @ Y
    return theta

def simula_arx(u, y_inicial, theta, na, nb):
    y_sim = np.zeros_like(u)
    y_sim[:max(na, nb)] = y_inicial[:max(na, nb)]
    for k in range(max(na, nb), len(u)):
        y_term = sum([-theta[i] * y_sim[k - (i + 1)] for i in range(na)])
        u_term = sum([theta[na + j] * u[k - (j + 1)] for j in range(nb)])
        y_sim[k] = y_term + u_term
    return y_sim

def mostra_modelo(theta, na, nb, nome, erro):
    print(f"\n=== {nome} ===")
    print("Parâmetros:", np.round(theta, 5))
    eq = "y(k) ="
    for i in range(na):
        eq += f" -({theta[i]:.5f})·y(k-{i+1})"
    for j in range(nb):
        eq += f" + ({theta[na+j]:.5f})·u(k-{j+1})"
    print(eq)
    print(f"Erro RMS: {erro:.6f}")

# ============================
# 4. Estimação e simulação
# ============================

# Modelo 1
theta1 = estima_arx(y, u, na=2, nb=1)
y_sim1 = simula_arx(u, y, theta1, na=2, nb=1)
erro1 = np.sqrt(np.mean((y - y_sim1) ** 2))

# Modelo 2
theta2 = estima_arx(y, u, na=3, nb=2)
y_sim2 = simula_arx(u, y, theta2, na=3, nb=2)
erro2 = np.sqrt(np.mean((y - y_sim2) ** 2))

# ============================
# 5. Resultados e gráfico
# ============================

mostra_modelo(theta1, 2, 1, "Modelo 1 (na=2, nb=1)", erro1)
mostra_modelo(theta2, 3, 2, "Modelo 2 (na=3, nb=2)", erro2)

plt.figure(figsize=(10,6))
plt.plot(tempo, y, 'k-', linewidth=2, label='Saída Real')
plt.plot(tempo, y_sim1, 'r--', linewidth=2, label='Modelo 1 (na=2, nb=1)')
plt.plot(tempo, y_sim2, 'b-.', linewidth=2, label='Modelo 2 (na=3, nb=2)')
plt.xlabel("Tempo")
plt.ylabel("Nível de Chuva (m³)")
plt.title("Comparação entre Modelos ARX e Dados Reais")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
