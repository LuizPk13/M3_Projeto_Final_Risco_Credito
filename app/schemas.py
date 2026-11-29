"""
Contrato de entrada e saída da API (Pydantic).
Os nomes dos campos são os mesmos das colunas usadas no treino do modelo.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Cliente(BaseModel):
    """Dados do cliente e do empréstimo solicitado."""

    person_age: int = Field(..., ge=18, le=100, description="Idade do cliente (anos)")
    person_income: float = Field(..., gt=0, description="Renda anual (US$)")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(
        ..., description="Moradia: aluguel, própria, financiada ou outro"
    )
    # Opcional: se vier vazio, o pipeline preenche com a mediana do treino
    person_emp_length: float | None = Field(
        None, ge=0, le=60, description="Tempo de emprego (anos)"
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ] = Field(..., description="Finalidade do empréstimo")
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Nota de crédito (A = melhor, G = pior)"
    )
    loan_amnt: float = Field(..., gt=0, description="Valor do empréstimo (US$)")
    # Opcional: se vier vazio, o pipeline preenche com a mediana do treino
    loan_int_rate: float | None = Field(
        None, ge=0, le=100, description="Taxa de juros anual (%)"
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(
        ..., description="Já teve inadimplência registrada? (Y = sim, N = não)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, description="Tempo de histórico de crédito (anos)"
    )

    # Exemplo que já aparece preenchido no Swagger (/docs)
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "person_age": 25,
                    "person_income": 45000,
                    "person_home_ownership": "RENT",
                    "person_emp_length": 3,
                    "loan_intent": "EDUCATION",
                    "loan_grade": "B",
                    "loan_amnt": 8000,
                    "loan_int_rate": 11.5,
                    "cb_person_default_on_file": "N",
                    "cb_person_cred_hist_length": 3,
                }
            ]
        }
    }


class Predicao(BaseModel):
    """Resposta da API."""

    probabilidade_inadimplencia: float = Field(
        ..., description="Probabilidade de calote (0 a 1)"
    )
    threshold: float = Field(..., description="Ponto de corte usado pelo modelo")
    previsao: Literal["Inadimplente", "Adimplente"]
    classificacao_risco: Literal["BAIXO", "MEDIO", "ALTO"]
    acao_recomendada: str
