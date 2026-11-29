"""
API de Risco de Crédito (FastAPI).
Rodar a partir da raiz do projeto:  uvicorn app.main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.schemas import Cliente, Predicao
from src.features import adicionar_comprometimento_renda

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_MODELO = RAIZ / "models" / "modelo_risco_credito.joblib"

# Acima desta probabilidade o risco é considerado ALTO (abaixo do threshold é BAIXO)
LIMITE_RISCO_ALTO = 0.60

artefato = {}  # guarda modelo, threshold e colunas carregados do .joblib


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo uma única vez, quando a API sobe."""
    artefato.update(joblib.load(CAMINHO_MODELO))
    yield


app = FastAPI(
    title="API de Risco de Crédito",
    description="Prevê a probabilidade de inadimplência de um cliente e recomenda uma ação.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def inicio():
    """Redireciona a página inicial para a documentação interativa."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """Verifica se a API está no ar e qual modelo está carregado."""
    return {
        "status": "ok",
        "modelo": artefato.get("nome"),
        "threshold": artefato.get("threshold"),
    }


@app.post("/predict", response_model=Predicao)
def predict(cliente: Cliente):
    """Recebe os dados do cliente e devolve probabilidade, risco e ação recomendada."""
    # 1. JSON -> DataFrame (campos vazios viram NaN para o pipeline preencher)
    dados = pd.DataFrame([cliente.model_dump()])
    dados[["person_emp_length", "loan_int_rate"]] = dados[
        ["person_emp_length", "loan_int_rate"]
    ].astype(float)

    # 2. Mesma feature do treino, calculada pela mesma função
    dados = adicionar_comprometimento_renda(dados)

    # 3. Colunas na mesma ordem usada no treino
    dados = dados[artefato["colunas"]]

    # 4. Probabilidade de inadimplência
    probabilidade = float(artefato["modelo"].predict_proba(dados)[0, 1])
    threshold = artefato["threshold"]

    # 5. Regra de negócio: classificação de risco e ação recomendada
    if probabilidade < threshold:
        risco, acao = "BAIXO", "Aprovar o crédito"
    elif probabilidade < LIMITE_RISCO_ALTO:
        risco, acao = "MEDIO", "Encaminhar para análise manual ou exigir garantias"
    else:
        risco, acao = "ALTO", "Recusar o crédito"

    return Predicao(
        probabilidade_inadimplencia=round(probabilidade, 4),
        threshold=threshold,
        previsao="Inadimplente" if probabilidade >= threshold else "Adimplente",
        classificacao_risco=risco,
        acao_recomendada=acao,
    )
