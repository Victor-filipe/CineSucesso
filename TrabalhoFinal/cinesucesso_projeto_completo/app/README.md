# CineSucesso — Vai ser sucesso?

Projeto que integra um backend em **FastAPI** e um frontend em **HTML5/CSS3/JavaScript (Vanilla)** para prever se um filme (hipotético ou real) teria perfil de **sucesso** — combinando sucesso financeiro (receita > orçamento) e boa recepção do público (nota ≥ 6,0) — a partir de um modelo de **classificação (Random Forest)** treinado com o TMDB 5000 Movie Dataset.

Diferente de uma ferramenta de clusterização (voltada a um time interno de curadoria), essa interface é pensada para **qualquer usuário final**: a pessoa preenche orçamento, duração, gêneros e a época de lançamento planejada, e recebe uma resposta direta — "Sucesso" ou "Não Sucesso" — junto com a probabilidade e os principais fatores considerados.

---

## Tecnologias Utilizadas

### Backend (`app.py`)
- **FastAPI**: framework para a API.
- **Pydantic**: validação dos dados de entrada.
- **Joblib / Scikit-Learn**: carregamento do modelo Random Forest e do `StandardScaler` treinados no notebook.
- **Pandas**: montagem do vetor de features na mesma ordem usada no treino.

### Frontend (`index.html`)
- HTML5 + JavaScript puro, sem frameworks.
- Formulário com sliders de orçamento/duração, seleção de ano/mês e gêneros.
- Exibição do veredito (Sucesso/Não Sucesso), da probabilidade e dos principais fatores considerados pelo modelo.

---

## Estrutura do Projeto

```text
app/
├── app.py                       # API FastAPI (Backend)
├── index.html                   # Interface do usuário (Frontend)
├── requirements.txt             # Dependências Python
├── README.md
└── modelos/
    ├── cinesucesso_model.pkl
    ├── cinesucesso_scaler.pkl
    └── cinesucesso_metadata.pkl
```

---

## Como Executar Localmente

```bash
# 1. Crie e ative um ambiente virtual (opcional, recomendado)
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Linux/Mac

# 2. Instale as dependências
pip install -r requirements.txt
# ou, no Windows, caso 'pip' não seja reconhecido:
py -m pip install -r requirements.txt

# 3. Rode o servidor
uvicorn app:app --reload --host 0.0.0.0 --port 8000
# ou: py -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Depois, acesse:
- Interface: http://localhost:8000
- Documentação interativa (Swagger UI): http://localhost:8000/docs

---

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| GET | `/` | Serve a interface (`index.html`) |
| GET | `/health` | Verifica se o modelo foi carregado |
| GET | `/opcoes` | Retorna os gêneros suportados pelo modelo |
| POST | `/predict` | Recebe os dados do filme e retorna o veredito de sucesso |

### Exemplo de requisição para `/predict`
```json
{
  "orcamento": 80000000,
  "duracao": 120,
  "ano_lancamento": 2026,
  "mes_lancamento": 7,
  "generos": ["Action", "Adventure"]
}
```

### Exemplo de resposta
```json
{
  "sucesso": true,
  "probabilidade_sucesso": 0.5643,
  "veredito": "Perfil de sucesso, mas com margem estreita — pequenos ajustes podem pesar bastante no resultado real.",
  "fatores": ["Duração", "Ano de lançamento", "Orçamento", "Mês de lançamento"]
}
```

---

## Aviso

Este projeto é uma atividade acadêmica de Machine Learning e não possui qualquer vínculo oficial com o TMDB (The Movie Database). Os dados utilizados são um dataset público (TMDB 5000 Movie Dataset). A previsão de sucesso é baseada apenas em fatores estruturais (orçamento, duração, gênero, época de lançamento) e não considera elenco, marketing ou outros fatores relevantes na prática.
