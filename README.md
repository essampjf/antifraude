# 💳 Detecção de Fraudes em Cartões de Crédito com Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/essampjf/antifraude/blob/main/ProjetoAntiFraude.ipynb)

Projeto de Ciência de Dados focado na detecção de transações fraudulentas em um cenário de **desbalanceamento extremo**, comparando modelos lineares e baseados em árvores, estratégias de reamostragem (`Undersampling` e `SMOTE`), ajuste de *thresholds* orientado ao negócio e explicabilidade com **SHAP**.

---

## 🎯 O Problema de Negócio

O conjunto de dados ([Credit Card Fraud Detection - ULB](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)) contém **284.807 transações**, das quais apenas **492 são fraudes (0,17%)**.

Nesse cenário:
- **A acurácia (~99,9%) é enganosa:** um modelo que classifica todas as compras como legítimas acerta 99,83% das vezes, mas falha em 100% das fraudes.
- **Existe um *trade-off* operacional claro:** deixar uma fraude passar gera prejuízo financeiro direto (baixo *Recall*), mas bloquear compras legítimas em excesso sobrecarrega o atendimento e gera atrito com o cliente (baixa *Precision*).

Por isso, a avaliação foi guiada por **Precision, Recall, F1-Score, Curva Precision-Recall (Average Precision - AP)** e pela contagem real de **fraudes detectadas vs. alarmes falsos**.

---

## 🛠️ Tecnologias Utilizadas

- **Linguagem e Ambiente:** Python 3, Jupyter Notebook / Google Colab
- **Manipulação e Visualização:** `pandas`, `numpy`, `matplotlib`
- **Machine Learning:** `scikit-learn` (`Pipeline`, `ColumnTransformer`, `GridSearchCV`), `xgboost`
- **Dados Desbalanceados:** `imbalanced-learn` (`ImbPipeline`, `RandomUnderSampler`, `SMOTE`)
- **Explicabilidade (XAI):** `shap` (`TreeExplainer`)

---

## 🧪 Metodologia e Etapas do Estudo

1. **Pré-processamento sem Vazamento de Dados (*Data Leakage*):**
   - Compressão de valores extremos em `Amount` com `np.log1p` (preservando transações de valor zero).
   - Padronização com `StandardScaler` ajustada **exclusivamente nos dados de treino**, validada primeiro manualmente e depois encapsulada em `Pipeline` + `ColumnTransformer`.
   - Avaliação do impacto da variável `Time` (mantida, removida e padronizada), confirmando a sensibilidade de escala na Regressão Logística e a invariância nos modelos de árvore.

2. **Pesos de Classe e Calibração de *Threshold*:**
   - Investigação do efeito de `class_weight="balanced"` combinado a diferentes limites de decisão (`0.30` a `0.99`) na Regressão Logística.

3. **Comparação de Modelos e Reamostragem no Mundo Real (`ImbPipeline`):**
   - Comparação entre **Regressão Logística**, **Random Forest** e **XGBoost** (otimizado via `GridSearchCV`).
   - Avaliação honesta de **Undersampling (1:1)** e **Oversampling (`SMOTE` com `sampling_strategy=0.1`)** aplicados apenas no treino, mantendo o conjunto de teste intacto (**85.443 transações reais**, sendo 148 fraudes).

4. **Explicabilidade (*Black Box → White Box*):**
   - Uso de **SHAP** em amostra equilibrada para interpretar o impacto das variáveis nas decisões do XGBoost, reduzindo o efeito "caixa-preta".

---

## 📊 Principais Resultados (Conjunto de Teste: 85.443 transações | 148 fraudes)

| Abordagem / Modelo | Threshold | Precision (Fraude) | Recall (Fraude) | F1-Score | Fraudes Detectadas | Alarmes Falsos |
|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística (Sem balanceamento) | 0.50 | 86,2% | 63,5% | 0.732 | 94 | 15 |
| Regressão Logística (`balanced`, padrão) | 0.50 | 6,4% | 87,8% | 0.119 | 130 | 1.906 |
| Regressão Logística (`balanced` + ajuste) | 0.99 | 62,6% | 80,4% | 0.704 | 119 | 71 |
| Random Forest + `SMOTE (0.1)` | 0.50 | 75,9% | **81,1%** | 0.784 | **120** | 38 |
| **XGBoost (`GridSearchCV`) + `SMOTE (0.1)`** | **0.50** | **84,4%** | **80,4%** | **0.824** | **119** | **22** |

### 📈 Comparação de Desempenho: Curvas ROC e Precision-Recall

![Curvas ROC e Precision-Recall dos Modelos](precisionrecall.png)

*Comparação entre Regressão Logística, Random Forest e XGBoost: à esquerda, as curvas ROC (AUC); à direita, as curvas Precision-Recall (AP), mais fiéis a dados desbalanceados, com o ponto vermelho indicando o threshold de decisão adotado em cada modelo.*

### 🔍 Explicabilidade do Modelo (SHAP - Beeswarm)

![Explicabilidade SHAP - Beeswarm](beeswarm.png)

*Impacto das variáveis nas decisões do XGBoost: pontos à direita aumentam a chance de fraude (vermelho = valor alto da variável, azul = valor baixo).*

### 💡 Destaques da Análise
- **O perigo do *Threshold* padrão com balanceamento:** usar `class_weight="balanced"` com limite `0.50` na Regressão Logística gerou ~1.900 falsos positivos; elevar o *threshold* para `0.99` reduziu os alarmes falsos para **71**, mantendo **80,4%** de recall.
- **Undersampling 1:1 avaliado sem ilusão:** ao manter o conjunto de teste na proporção real (em vez de reduzir o teste para 50/50), ficou claro que descartar 99,8% das compras legítimas do treino degrada severamente a precisão dos modelos.
- **Melhor equilíbrio geral:** o **XGBoost com `SMOTE (0.1)`** detectou **119 das 148 fraudes** gerando **apenas 22 alarmes falsos** em mais de 85 mil transações.

---

## ▶️ Como Executar

### Opção 1: Google Colab (Recomendado)
1. Faça o download do arquivo `.ipynb` deste repositório.
2. Abra no [Google Colab](https://colab.research.google.com/) e execute as células em sequência (todas as bibliotecas já vêm pré-instaladas, exceto `shap` caso necessário: `!pip install shap`).

### Opção 2: Ambiente Local
```bash
# Clone o repositório
git clone https://github.com/essampjf/antifraude.git
cd antifraude

# Instale as dependências
pip install -r requirements.txt

# Inicie o Jupyter Notebook
jupyter notebook
```

---

## 🚀 Limitações e Próximos Passos

- **Validação dedicada para o *Threshold*:** neste estudo exploratório, os *thresholds* foram comparados diretamente no conjunto de teste. Em produção, o próximo passo é calibrar o limite ótimo em um conjunto de validação separado (ou via validação cruzada).
- **Matriz de custo financeiro:** incorporar o valor monetário de cada transação (`Amount`) e o custo operacional de verificação para otimizar diretamente a economia financeira gerada pelo modelo.
