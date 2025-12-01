# -*- coding: utf-8 -*-
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import json
from textwrap import dedent

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


DATA_URL = "https://raw.githubusercontent.com/marciogarridoLaCop/UV_Ciencia_de_dados/refs/heads/main/hipoteses/Precos_de_casas.csv"
FEATURE_COL = "area_primeiro_andar"
TARGET_COL = "preco_de_venda"
N_RESAMPLES = 1000
RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_URL)
    return df


def bootstrap_means(series, n_resamples):
    """Return distribution of sample means using bootstrap with replacement."""
    rng = np.random.default_rng(123)
    n = len(series)
    values = series.to_numpy()
    means = [values[rng.integers(0, n, n)].mean() for _ in range(n_resamples)]
    return np.array(means)


def plot_original_vs_bootstrap(y_original, y_bootstrap, path):
    plt.figure(figsize=(10, 5))
    plt.hist(y_original, bins=40, alpha=0.6, label="Original", color="steelblue")
    plt.hist(y_bootstrap, bins=40, alpha=0.6, label="Bootstrap", color="orange")
    plt.xlabel("Preco de venda")
    plt.ylabel("Frequencia")
    plt.title("Distribuicao: preco de venda (original x bootstrap)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_bootstrap_means(means, original_mean, path):
    plt.figure(figsize=(8, 5))
    plt.hist(means, bins=40, color="purple", alpha=0.7)
    plt.axvline(original_mean, color="black", linestyle="--", label="Media original")
    plt.axvline(means.mean(), color="red", linestyle="-", label="Media bootstrap")
    plt.xlabel("Media amostral do preco de venda")
    plt.ylabel("Frequencia")
    plt.title("Distribuicao das medias (bootstrap)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_regression(x, y, model, path):
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, alpha=0.3, color="gray", label="Dados bootstrap")
    x_line = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)
    x_line_df = pd.DataFrame(x_line, columns=[FEATURE_COL])
    y_line = model.predict(x_line_df)
    plt.plot(x_line_df[FEATURE_COL], y_line, color="red", linewidth=2.5, label="Regressao linear")
    plt.xlabel("Area do primeiro andar (m2)")
    plt.ylabel("Preco de venda")
    plt.title("Regressao linear (bootstrap)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def fit_linear_regression(df):
    X = df[[FEATURE_COL]]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "model": model,
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "r2": float(r2_score(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "correlation": float(np.corrcoef(X[FEATURE_COL], y)[0, 1]),
    }


def main():
    df_original = load_data()
    y_original = df_original[TARGET_COL]
    original_mean = float(y_original.mean())

    # Amostragem bootstrap
    bootstrap_df = df_original.sample(frac=1.0, replace=True, random_state=999)
    y_bootstrap = bootstrap_df[TARGET_COL]
    bootstrap_mean = float(y_bootstrap.mean())
    means_distribution = bootstrap_means(y_bootstrap, N_RESAMPLES)

    # Teste de hipótese: média bootstrap igual à média original
    stat, p_value = stats.ttest_1samp(y_bootstrap, popmean=original_mean)
    alpha = 0.05
    reject_h0 = p_value < alpha

    # Regressão na amostra bootstrap
    reg_boot = fit_linear_regression(bootstrap_df)

    # Regressão na amostra original (para comparação)
    reg_original = fit_linear_regression(df_original)

    # Geração de gráficos
    plot_original_vs_bootstrap(
        y_original,
        y_bootstrap,
        OUTPUT_DIR / "dist_original_vs_bootstrap.png",
    )
    plot_bootstrap_means(
        means_distribution,
        original_mean,
        OUTPUT_DIR / "bootstrap_means.png",
    )
    plot_regression(
        bootstrap_df[[FEATURE_COL]],
        y_bootstrap,
        reg_boot["model"],
        OUTPUT_DIR / "regressao_bootstrap.png",
    )

    summary = {
        "dataset_rows": len(df_original),
        "feature": FEATURE_COL,
        "target": TARGET_COL,
        "original_mean": original_mean,
        "bootstrap_mean": bootstrap_mean,
        "bootstrap_mean_of_means": float(means_distribution.mean()),
        "bootstrap_std_of_means": float(means_distribution.std()),
        "t_test": {
            "h0": "Media bootstrap igual a media original",
            "statistic": float(stat),
            "p_value": float(p_value),
            "alpha": alpha,
            "reject_h0": bool(reject_h0),
        },
        "regression_bootstrap": {
            "slope": reg_boot["slope"],
            "intercept": reg_boot["intercept"],
            "r2": reg_boot["r2"],
            "mse": reg_boot["mse"],
            "correlation": reg_boot["correlation"],
        },
        "regression_original": {
            "slope": reg_original["slope"],
            "intercept": reg_original["intercept"],
            "r2": reg_original["r2"],
            "mse": reg_original["mse"],
            "correlation": reg_original["correlation"],
        },
    }

    def fmt_num(x):
        return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

    human_readable = dedent(
        f"""
        === Resumo da análise ===
        Linhas no dataset: {summary['dataset_rows']}
        Variável explicativa (X): {summary['feature']}
        Variável alvo (y): {summary['target']}

        Médias
          - Original: R$ {fmt_num(summary['original_mean'])}
          - Nova amostra (bootstrap): R$ {fmt_num(summary['bootstrap_mean'])}
          - Média das médias (bootstrap): R$ {fmt_num(summary['bootstrap_mean_of_means'])} (desvio: {fmt_num(summary['bootstrap_std_of_means'])})

        Teste t (H0: média bootstrap = média original)
          - Estatística t: {summary['t_test']['statistic']:.4f}
          - p-valor: {summary['t_test']['p_value']:.4f}
          - alpha: {summary['t_test']['alpha']}
          - Decisão: {"Rejeita H0" if summary['t_test']['reject_h0'] else "Não rejeita H0"}

        Regressão (nova amostra)
          - Equação: preço = {fmt_num(summary['regression_bootstrap']['intercept'])} + {fmt_num(summary['regression_bootstrap']['slope'])} * área
          - R2: {summary['regression_bootstrap']['r2']:.4f}
          - MSE: {fmt_num(summary['regression_bootstrap']['mse'])}
          - Correlação: {summary['regression_bootstrap']['correlation']:.4f}

        Regressão (original)
          - Equação: preço = {fmt_num(summary['regression_original']['intercept'])} + {fmt_num(summary['regression_original']['slope'])} * área
          - R2: {summary['regression_original']['r2']:.4f}
          - MSE: {fmt_num(summary['regression_original']['mse'])}
          - Correlação: {summary['regression_original']['correlation']:.4f}
        """
    ).strip()

    print(human_readable)


if __name__ == "__main__":
    main()
