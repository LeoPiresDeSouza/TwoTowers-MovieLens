from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# app/models/settings.py → sobe até a raiz do projeto (src-treinamento/.env)
ENV = Path(__file__).resolve().parents[2] / ".env"

class Settings(BaseSettings):

    DB_HOST: str
    DB_PORT: int = 5432
    DB_NAME: str
    DB_USER: str
    DB_PASSWORD: str

    # Uma Dense(64, relu) antes da Dense de 32, nas duas torres.
    # 10 épocas e a semente 42 são a configuração medida no documento
    # de resultados. O .env pode trocar esses três números.
    CAMADAS_DENSAS: int = 1
    EPOCHS: int = 10
    SEED: int = 42

    # Fração dos pares de treino em que o usuario_idx vira 0.
    # 0.1 liga o ID dropout (padrão da v2, e também da v3). 0.0 desliga.
    # Sem ganho medido (capítulo 18 da apostila).
    ID_DROPOUT: float = 0.1

    # True junta ao treino as notas da aplicação (view avaliacoes_app).
    # A v3 é a v2 com essas notas. False deixa o split só com o ml-100k.
    NOTAS_APP: bool = True

    # Configurações do Pydantic para carregar variáveis de ambiente.
    # extra="ignore" permite que variáveis de ambiente adicionais sejam ignoradas sem gerar erros.
    
    model_config = SettingsConfigDict(
        env_file=ENV,
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Instanciação da classe Settings para carregar as configurações do arquivo .env

settings = Settings()