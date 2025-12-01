# Guia de Execução

## Requisitos
- Python 3.10+ instalado (recomendo baixar de python.org).  
- Pip funcional.

## Instalação (sugestão com ambiente virtual)
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
pip install --upgrade pip
pip install pandas numpy matplotlib scipy scikit-learn
```

## Como rodar a análise
```bash
python analise_bootstrap_regressao.py
```

O script:
- Baixa automaticamente o dataset original (`Precos_de_casas.csv`) do GitHub.
- Gera uma nova amostra bootstrap, executa teste t e regressão linear.
- Salva gráficos em `outputs/`:
  - `dist_original_vs_bootstrap.png`
  - `bootstrap_means.png`
  - `regressao_bootstrap.png`
- Imprime no terminal um resumo em JSON com médias, teste de hipótese e métricas da regressão.

## Verificando resultados
1) Abra os PNG em `outputs/` para visualizar distribuições e a reta da regressão.
2) Confira o resumo JSON no console para estatísticas (médias, p-valor, R², MSE, coeficientes).
