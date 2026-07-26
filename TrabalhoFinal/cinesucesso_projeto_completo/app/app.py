# Como executar:
# 1. pip install -r requirements.txt
# 2. uvicorn app:app --reload --host 0.0.0.0 --port 8000
# 3. Acessar http://localhost:8000
# 4. Documentação da API: http://localhost:8000/docs

import os
import logging
from datetime import date
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException, status, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict, field_validator
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("CineSucessoAPI")

model: Optional[Any] = None
scaler: Optional[Any] = None
metadata: Optional[Dict[str, Any]] = None

app = FastAPI(
    title="CineSucesso API",
    description="API que prevê se um filme (a partir de orçamento, duração, gêneros e data de lançamento) tem perfil de sucesso, usando um modelo Random Forest.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Converte os erros de validação do Pydantic (listas de objetos) em uma mensagem única e legível."""
    mensagens = []
    for erro in exc.errors():
        msg = erro.get("msg", "Valor inválido")
        # Remove prefixo técnico "Value error, " quando presente
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        mensagens.append(msg)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": " ".join(mensagens) if mensagens else "Dados inválidos fornecidos."},
    )


@app.on_event("startup")
def load_models() -> None:
    global model, scaler, metadata
    logger.info("Iniciando carregamento do modelo CineSucesso...")

    caminhos = {
        "model": os.path.join("modelos", "cinesucesso_model.pkl"),
        "scaler": os.path.join("modelos", "cinesucesso_scaler.pkl"),
        "metadata": os.path.join("modelos", "cinesucesso_metadata.pkl"),
    }

    faltando = [nome for nome, caminho in caminhos.items() if not os.path.exists(caminho)]
    if faltando:
        logger.error(
            f"ERRO DE INICIALIZAÇÃO: Arquivo(s) não encontrado(s): {faltando}. "
            "A API iniciará, mas o endpoint '/predict' retornará status 503 Service Unavailable."
        )
        return

    try:
        model = joblib.load(caminhos["model"])
        scaler = joblib.load(caminhos["scaler"])
        metadata = joblib.load(caminhos["metadata"])
        logger.info("Sucesso: Modelo Random Forest, Scaler e metadados carregados com êxito!")
    except Exception as e:
        logger.error(f"Falha crítica ao carregar os arquivos de modelo: {str(e)}")


class FilmeInput(BaseModel):
    orcamento: float = Field(..., gt=0, le=500_000_000, description="Orçamento estimado do filme, em dólares")
    duracao: float = Field(..., gt=0, le=400, description="Duração do filme, em minutos")
    ano_lancamento: int = Field(..., ge=2000, le=2050, description="Ano planejado de lançamento (deve ser o ano atual ou um ano futuro)")

    @field_validator("ano_lancamento")
    @classmethod
    def ano_nao_pode_ser_passado(cls, v: int) -> int:
        ano_atual = date.today().year
        if v < ano_atual:
            raise ValueError(f"O ano de lançamento não pode ser anterior ao ano atual ({ano_atual}).")
        return v
    mes_lancamento: int = Field(..., ge=1, le=12, description="Mês planejado de lançamento (1-12)")
    generos: List[str] = Field(..., description="Lista de gêneros do filme (dentre os suportados)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "orcamento": 80000000,
                "duracao": 120,
                "ano_lancamento": 2026,
                "mes_lancamento": 7,
                "generos": ["Action", "Adventure"],
            }
        }
    )


class SucessoOutput(BaseModel):
    sucesso: bool = Field(..., description="Se o modelo prevê que o filme seria um sucesso")
    probabilidade_sucesso: float = Field(..., description="Probabilidade estimada de sucesso (0 a 1)")
    veredito: str = Field(..., description="Frase resumindo o resultado, para exibição direta ao usuário")
    fatores: List[str] = Field(..., description="Principais fatores que mais pesaram na decisão, para este modelo")


@app.get("/", response_class=FileResponse)
def read_root() -> FileResponse:
    for path in ["index.html", "cinesucesso_app/index.html", "../index.html"]:
        if os.path.exists(path):
            return FileResponse(path)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Arquivo index.html não foi encontrado. Verifique se ele está no diretório correto.",
    )


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check() -> Dict[str, Any]:
    if model is None or metadata is None:
        return {
            "status": "warning",
            "message": "API online, mas o modelo não foi carregado do diretório 'modelos/'.",
            "modelo_carregado": False,
        }
    return {
        "status": "healthy",
        "message": "Modelo pronto para consumo. Modelo e scaler carregados.",
        "modelo_carregado": True,
    }


@app.get("/opcoes", status_code=status.HTTP_200_OK)
def opcoes() -> Dict[str, Any]:
    """Retorna os gêneros suportados e a faixa de anos válida, para preencher os campos da interface."""
    if metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Metadados do modelo não disponíveis.",
        )
    ano_atual = date.today().year
    return {
        "generos": metadata["top_generos"],
        "ano_minimo": ano_atual,
        "ano_maximo": ano_atual + 10,
        "aviso_dados_treino": (
            "O modelo foi treinado com filmes lançados entre 1916 e 2016 (limite do dataset TMDB 5000). "
            "Anos além de 2016 são uma extrapolação do modelo, tratada como simulação de um lançamento futuro planejado."
        ),
    }


@app.post("/predict", response_model=SucessoOutput, status_code=status.HTTP_200_OK)
def predict(filme: FilmeInput) -> SucessoOutput:
    global model, scaler, metadata

    if model is None or scaler is None or metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O modelo não está disponível no momento. Verifique se os arquivos .pkl existem na pasta 'modelos/'.",
        )

    try:
        feature_columns: List[str] = metadata["feature_columns"]
        top_generos: List[str] = metadata["top_generos"]

        generos_invalidos = [g for g in filme.generos if g not in top_generos]
        if generos_invalidos:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Gênero(s) não suportado(s) pelo modelo: {generos_invalidos}. Use apenas: {top_generos}",
            )
        if len(filme.generos) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Selecione ao menos um gênero.",
            )

        linha = {col: 0 for col in feature_columns}
        linha["budget"] = filme.orcamento
        linha["runtime"] = filme.duracao
        linha["release_year"] = filme.ano_lancamento
        linha["release_month"] = filme.mes_lancamento

        for g in filme.generos:
            col_name = f"genre_{g.replace(' ', '_')}"
            if col_name in linha:
                linha[col_name] = 1

        dados_filme = pd.DataFrame([linha], columns=feature_columns)
        dados_scaled = scaler.transform(dados_filme)

        pred = int(model.predict(dados_scaled)[0])
        proba = float(model.predict_proba(dados_scaled)[0][1])

        # Principais fatores (importância global do modelo, filtrados pelo que foi informado)
        importancias = pd.Series(model.feature_importances_, index=feature_columns)
        top_fatores = importancias.sort_values(ascending=False).head(4)
        nomes_amigaveis = {
            "budget": "Orçamento",
            "runtime": "Duração",
            "release_year": "Ano de lançamento",
            "release_month": "Mês de lançamento",
        }
        fatores = [nomes_amigaveis.get(f, f.replace("genre_", "Gênero: ").replace("_", " ")) for f in top_fatores.index]

        if pred == 1 and proba >= 0.65:
            veredito = "Alto potencial de sucesso — orçamento, duração e época combinam com o perfil de filmes bem-sucedidos."
        elif pred == 1:
            veredito = "Perfil de sucesso, mas com margem estreita — pequenos ajustes podem pesar bastante no resultado real."
        elif proba >= 0.4:
            veredito = "Perfil arriscado — o modelo está em dúvida, o filme fica na fronteira entre sucesso e fracasso."
        else:
            veredito = "Baixo potencial de sucesso, considerando apenas os fatores estruturais informados."

        return SucessoOutput(
            sucesso=bool(pred),
            probabilidade_sucesso=round(proba, 4),
            veredito=veredito,
            fatores=fatores,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro interno durante o processamento da predição: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro interno ao processar predição: {str(e)}",
        )
