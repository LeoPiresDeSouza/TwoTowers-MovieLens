
def select_carga_filmes() -> str:
    """
    Função para retornar a query SQL para selecionar os dados da tabela filmes.
    """
    return """
    SELECT filme_id, titulo, data_lancamento, 
            genero_unknown, genero_action, genero_adventure, genero_animation,
            genero_children, genero_comedy, genero_crime, genero_documentary,
            genero_drama, genero_fantasy, genero_filmnoir, genero_horror, 
            genero_musical, genero_mystery, genero_romance, genero_scifi, 
            genero_thriller, genero_war, genero_western
    FROM filmes;
    """


def select_carga_usuarios() -> str:
    """
    Função para retornar a query SQL para selecionar os dados da tabela usuarios.
    """
    
    return """
    SELECT *
    FROM usuarios;
    """


def select_carga_avaliacoes() -> str:
    """
    Função para retornar a query SQL para selecionar os dados da tabela avaliacoes.

    Em relação às datas, no treinamento, a ressalva é que o modelo só aceita números.
    Um tensor do TensorFlow não tem tipo "data". Na etapa de features vamos precisar
    de algo como "dias desde a avaliação", e aí a data precisa virar número.

    Na consulta o tipo que chega é este:

        avaliado_em    datetime64[us, UTC]

    O [us] quer dizer microssegundos. O pandas 3 mudou a resolução padrão, que antes
    era [ns] (nanossegundos). Muitos tutoriais convertem data em segundos com
    df["avaliado_em"].astype("int64") // 10**9. Isso só é certo em nanossegundos.
    Com [us], o resultado sai mil vezes menor, e nada dá erro. A forma que não
    depende da resolução é subtrair datas:

        epoca = pd.Timestamp("1970-01-01", tz="UTC")
        segundos = (df["avaliado_em"] - epoca) // pd.Timedelta(seconds=1)

    Decisão: avaliado_em na camada de dados; conversão explícita para número só
    na etapa de features.

    Não é necessário trazer avaliado_em_unix: avaliado_em deriva dela.
    Ela é GENERATED ALWAYS AS (to_timestamp(avaliado_em_unix)), ou seja, o Postgres
    a calcula a partir da outra.

    avaliado_em_unix é um timestamp Unix: segundos desde 1º de janeiro de 1970,
    00:00:00 UTC (a época Unix).
    """
    return """
    SELECT usuario_id, filme_id, nota, avaliado_em
    FROM avaliacoes;
    """
