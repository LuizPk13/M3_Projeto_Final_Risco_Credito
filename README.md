# 💳 Previsão de Risco de Crédito

Neste projeto, construí um modelo de Machine Learning que prevê se um cliente vai ficar inadimplente em um empréstimo e disponibilizei esse modelo em uma API REST com FastAPI.

**Opção escolhida:** Opção A — Risco de Crédito (Setor Financeiro)

---

## 1. Contexto e objetivo de negócio

Um banco precisa decidir, antes de liberar o crédito, se o cliente vai pagar em dia (`loan_status = 0`) ou se vai dar calote (`loan_status = 1`).

O modelo pode errar de dois jeitos, e os dois custam dinheiro:

| Erro | O que acontece | Custo para o banco |
|---|---|---|
| **Falso Negativo** | Aprova um cliente que vai dar calote | Perde o valor emprestado |
| **Falso Positivo** | Recusa um cliente que pagaria em dia | Perde os juros que ganharia |

Como o calote custa muito mais que os juros perdidos, meu objetivo foi **reduzir o prejuízo total**, e não só acertar mais.

---

## 2. Principais descobertas da EDA

- **Base:** 32.581 clientes e 12 colunas.
- **Alvo desbalanceado:** 78% adimplentes e 22% inadimplentes. Por isso não usei a acurácia como métrica principal e tratei o desbalanceamento com `class_weight="balanced"`.
- **Nota de crédito:** é o sinal mais forte. A inadimplência vai de **10% na nota A até 98% na nota G**.
- **Correlação com o alvo:** quanto maior a parte da renda comprometida com o empréstimo (0,38) e maior a taxa de juros (0,34), maior a inadimplência.
- **Idade e tempo de histórico de crédito** andam muito juntos (0,86), o que faz sentido.

### Limpeza

| Problema | O que encontrei | O que fiz |
|---|---|---|
| Duplicadas | 165 linhas | Removi |
| Erros de cadastro | 7 registros com idade acima de 100 anos ou mais de 60 anos de emprego | Removi (são impossíveis) |
| Nulos | `person_emp_length` (887) e `loan_int_rate` (3.094) | Preenchi com a **mediana**, dentro do pipeline |
| Renda alta | 1.474 clientes acima do limite do IQR (US$ 140.250) | Mantive (são rendas reais) |

Escolhi a **mediana** porque `person_emp_length` é assimétrica (skew 1,25) e a média seria puxada pelos valores altos. Na `loan_int_rate`, média e mediana são praticamente iguais (11,02 e 10,99), então usei a mediana nas duas para manter um critério só.

A base final ficou com **32.409 clientes**.

---

## 3. Dicionário de dados

| Coluna | Descrição |
|---|---|
| `person_age` | Idade do cliente |
| `person_income` | Renda anual (US$) |
| `person_home_ownership` | Moradia: `RENT` (aluguel), `OWN` (própria), `MORTGAGE` (financiada), `OTHER` |
| `person_emp_length` | Tempo de emprego (anos) |
| `loan_intent` | Finalidade do empréstimo |
| `loan_grade` | Nota de crédito (A = melhor, G = pior) |
| `loan_amnt` | Valor do empréstimo (US$) |
| `loan_int_rate` | Taxa de juros (%) |
| `loan_status` | **Alvo:** 1 = inadimplente, 0 = adimplente |
| `loan_percent_income` | Empréstimo ÷ renda (removida por ser redundante com a nova feature) |
| `cb_person_default_on_file` | Já teve inadimplência registrada (Y/N) |
| `cb_person_cred_hist_length` | Tempo de histórico de crédito (anos) |
| **`comprometimento_renda`** | **Nova feature:** `(loan_amnt / person_income) * 100`, ou seja, quantos % da renda anual o empréstimo representa |

A nova feature está em `src/features.py`, numa função que é usada **igual** no treino e na API. Ela também protege contra divisão por zero.

---

## 4. Modelagem

### Como evitei vazamento de dados (data leakage)

1. Separei **treino (80%) e teste (20%)** com `stratify`, antes de qualquer cálculo. Os dois ficaram com 21,9% de inadimplentes.
2. Coloquei imputação, escala (`StandardScaler`) e encoding (`OneHotEncoder`) dentro de um **Pipeline**, ajustado só no treino.
3. Tratei o desbalanceamento com `class_weight="balanced"`, que atua apenas no treino.

### Comparação dos modelos

Testei duas famílias, variando a complexidade de cada uma:

| Modelo | F1 treino | F1 teste | ROC-AUC teste |
|---|---:|---:|---:|
| Regressão Logística C=0.001 | 0,617 | 0,628 | 0,863 |
| Regressão Logística C=0.01 | 0,641 | 0,639 | 0,873 |
| Regressão Logística C=0.1 | 0,646 | 0,638 | 0,874 |
| **Regressão Logística C=1** | 0,647 | 0,641 | 0,874 |
| Regressão Logística C=10 | 0,646 | 0,640 | 0,874 |
| Random Forest depth=4 | 0,702 | 0,706 | 0,895 |
| Random Forest depth=8 | 0,779 | 0,770 | 0,922 |
| **Random Forest depth=12** | 0,872 | 0,801 | 0,934 |
| Random Forest depth=16 | 0,956 | 0,818 | 0,937 |
| Random Forest sem limite | 0,999 | 0,823 | 0,936 |

**Overfitting:**
- Na **Regressão Logística**, treino e teste ficaram colados em todos os casos. Não houve overfitting, mas o modelo parou de melhorar em F1 ~0,64.
- Na **Random Forest**, a partir da profundidade 12 o treino começa a se afastar do teste. Com 16 e sem limite, o treino chega a F1 0,999: o modelo decorou os dados e o teste quase não melhora.

Escolhi como finalistas a **Regressão Logística C=1** e a **Random Forest depth=12**, que é o ponto de equilíbrio.

---

## 5. Veredito

Calculei o prejuízo de cada erro em dinheiro (calote = valor emprestado; recusa errada = juros de 1 ano) e procurei o **threshold** com o menor custo. Fiz essa escolha só com a base de treino (validação cruzada) e conferi o resultado no teste:

| Modelo | Threshold | Calotes aprovados | Bons pagadores recusados | Custo no teste |
|---|---:|---:|---:|---:|
| Regressão Logística | 0,50 | 307 | 939 | US$ 4,07 mi |
| Regressão Logística | 0,35 | 200 | 1.570 | US$ 3,51 mi |
| Random Forest | 0,50 | 340 | 195 | US$ 3,42 mi |
| **Random Forest** | **0,30** | **177** | 1.048 | **US$ 2,89 mi** |

**Modelo campeão: Random Forest (profundidade 12) com threshold 0,30.**

- Teve o menor custo de todos os cenários.
- Em relação ao threshold padrão (0,5), os calotes aprovados caíram de 340 para 177, e o prejuízo caiu cerca de US$ 526 mil.
- Ele recusa mais bons pagadores, mas como cada calote custa muito mais que os juros perdidos, a conta fecha a favor.

O modelo foi salvo com o threshold em `models/modelo_risco_credito.joblib`.

---

## 6. API

A API carrega o modelo quando sobe e tem dois endpoints:

- **`GET /health`**: mostra se a API está no ar e qual modelo está carregado.
- **`POST /predict`**: recebe os dados do cliente e devolve a probabilidade de calote, o risco e a ação recomendada.

| Probabilidade de calote | Risco | Ação recomendada |
|---|---|---|
| Abaixo de 0,30 | BAIXO | Aprovar o crédito |
| Entre 0,30 e 0,60 | MÉDIO | Análise manual ou exigir garantias |
| 0,60 ou mais | ALTO | Recusar o crédito |

Os dados de entrada são validados com Pydantic (`app/schemas.py`). Uma idade de 144 anos ou uma nota de crédito inexistente, por exemplo, são recusadas com erro 422.

**Exemplo de requisição:**
```json
{
  "person_age": 23,
  "person_income": 18000,
  "person_home_ownership": "RENT",
  "person_emp_length": 0,
  "loan_intent": "MEDICAL",
  "loan_grade": "E",
  "loan_amnt": 15000,
  "loan_int_rate": 18.5,
  "cb_person_default_on_file": "Y",
  "cb_person_cred_hist_length": 2
}
```

**Resposta:**
```json
{
  "probabilidade_inadimplencia": 0.9748,
  "threshold": 0.3,
  "previsao": "Inadimplente",
  "classificacao_risco": "ALTO",
  "acao_recomendada": "Recusar o crédito"
}
```

---

## 7. Como rodar o projeto

```bash
# 1. Clonar o repositório
git clone https://github.com/LuizPk13/M3_Projeto_Final_Risco_Credito.git
cd M3_Projeto_Final_Risco_Credito

# 2. Criar e ativar o ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. Subir a API
uvicorn app.main:app --reload
```

Depois acesse **http://127.0.0.1:8000**. A página abre direto no Swagger (`/docs`), onde dá para testar o `/health` e o `/predict`.

Para refazer a análise e o modelo, rode os notebooks na ordem: `01_eda_limpeza.ipynb` e `02_modelagem.ipynb`.

---

## 8. Estrutura de pastas

```text
M3_Projeto_Final_Risco_Credito/
├── app/
│   ├── main.py              # API FastAPI (/health e /predict)
│   └── schemas.py           # Contrato de entrada e saída (Pydantic)
├── data/
│   ├── credit_risk_dataset.csv   # Base original
│   └── credit_risk_limpo.csv     # Base após a limpeza
├── models/
│   └── modelo_risco_credito.joblib  # Pipeline campeão + threshold
├── notebooks/
│   ├── 01_eda_limpeza.ipynb  # Análise exploratória e limpeza
│   └── 02_modelagem.ipynb    # Pipeline, modelos, overfitting e threshold
├── src/
│   └── features.py           # Função da feature comprometimento_renda
├── requirements.txt
└── README.md
```

---

## 9. Versionamento

Desenvolvi o projeto por etapas, com uma branch para cada fase e Pull Requests para a `develop`:

`feat/eda-limpeza` → `feat/feature-engineering` → `feat/pipeline-modelagem` → `feat/api-fastapi`

---

## 10. Autor

**Luiz Fernando de Jesus Silva Homem** · [GitHub](https://github.com/LuizPk13)

Projeto Final — Integração de IA com Dados — SENAI/SC

Usei o Claude (Anthropic) como apoio para orientação técnica e revisão de código.
