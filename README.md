# Triagem de Pedidos de Manutenção

[![Python](docs/imagens/selos/python.svg)](https://www.python.org)
[![scikit-learn](docs/imagens/selos/scikit_learn.svg)](https://scikit-learn.org)
[![Pandas](docs/imagens/selos/pandas.svg)](https://pandas.pydata.org)
[![Jupyter](docs/imagens/selos/jupyter.svg)](triagem_pedidos_manutencao.ipynb)

Classificador que estima se um pedido de manutenção de um campus é **urgente**, usando apenas a informação disponível no momento do registo. Compara três famílias de modelos: **árvore de decisão**, **Random Forest** e **rede neuronal MLP**. A escolha minimiza o custo dos erros, em que deixar passar uma urgência custa quatro vezes mais do que um falso alarme.

A previsão é uma recomendação para apoiar a triagem humana, não para a substituir.

Projeto final da unidade curricular **Inteligência Artificial**, Universidade da Beira Interior (2026/2027).

**Autores:** Bruno Vicente (55300) · Daniel Jimenez (53566) · Vasco Trindade (53698)

---

## Índice

- [Resultados](#resultados)
- [Dados](#dados)
- [Metodologia](#metodologia)
- [Modelos comparados](#modelos-comparados)
- [Instalação](#instalação)
- [Utilização](#utilização)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Limitações](#limitações)
- [Utilização de IA](#utilização-de-ia)
- [Documentação](#documentação)
- [Licença](#licença)

---

## Resultados

A solução escolhida na validação foi a **Random Forest RF2** (300 árvores, profundidade máxima 6) com **limiar 0,20**.

| Métrica | Validação | Teste |
|---|---:|---:|
| **Custo médio** | **0,558** | **0,537** |
| Recall | 73,5 % | 78,2 % |
| Precision | 37,6 % | 37,2 % |
| F1 | 0,498 | 0,504 |
| Accuracy | 63,7 % | 62,3 % |
| Taxa de sinalização | 47,8 % | 51,5 % |
| Falsos negativos | 39 | 32 |
| Falsos positivos | 179 | 194 |

- **Supera as referências simples.** Na validação, a melhor delas, «todos urgentes», tem custo 0,755.
- **Deteta a maioria das urgências:** 115 das 147 do teste.
- **Tem um preço:** cerca de metade dos pedidos é sinalizada, e a maior parte dos sinalizados não é urgente.

![Custo médio de cada configuração na validação, para os cinco limiares](docs/imagens/custo_por_limiar.png)

*O limiar 0,20 tem o menor custo nas seis configurações, porque um falso negativo custa quatro vezes mais do que um falso positivo.*

## Dados

Os dados são simulados e foram fornecidos pela docente, já divididos em três conjuntos. A divisão original é mantida.

| Conjunto | Pedidos | Urgentes | Utilização |
|---|---:|---:|---|
| Treino | 1 800 | 24,6 % | Exploração, preparação e aprendizagem |
| Validação | 600 | 24,5 % | Escolha da configuração e do limiar |
| Teste | 600 | 24,5 % | Avaliação final, depois de fixadas as escolhas |

Cada pedido tem dez atributos:

| Tipo | Atributos |
|---|---|
| Numéricos | `utilizadores_afetados`, `horas_desde_deteccao`, `reincidencias_30d`, `idade_anos` |
| Categóricos | `equipamento`, `contexto`, `interrupcao_total`, `alternativa_disponivel`, `sinal_seguranca`, `periodo` |

Cinco destes atributos têm valores em falta, entre 3,8 % e 6,4 % no treino. O identificador `id_pedido` e o alvo `urgente` nunca são entradas dos modelos.

![Proporção de pedidos urgentes com e sem sinal de segurança, no treino](docs/imagens/urgencia_por_sinal_seguranca.png)

*O sinal de segurança está associado à urgência, mas não chega: 369 das 442 urgências do treino não o têm.*

## Metodologia

```mermaid
flowchart LR
    treino[("Treino<br/>1 800")]
    validacao[("Validação<br/>600")]
    teste[("Teste<br/>600")]

    eda["Auditoria e<br/>5 figuras"]
    modelos["Preparação e<br/>6 configurações"]
    limiares["5 limiares<br/>menor custo médio"]
    decisao["Decisão fixada<br/>RF2 com 0,20"]
    final["Novo ajuste em<br/>treino + validação"]
    aval["Avaliação final"]

    treino --> eda --> modelos --> limiares --> decisao --> final --> aval
    validacao --> limiares
    validacao --> final
    teste --> aval
```

**Critério de escolha.** O custo médio na validação:

```text
Custo médio = (4 × FN + FP) / N
```

**Sem fuga de informação.** Durante a comparação, as medianas, as categorias e a escala são aprendidas só no treino, com `Pipeline` e `ColumnTransformer`. Os rótulos do teste só são lidos depois de calculadas as previsões finais.

**Preparação.** Mediana nos atributos numéricos, categoria explícita `em_falta` nos categóricos e one-hot encoding. Só o MLP usa padronização dos atributos numéricos.

## Modelos comparados

Custo médio na validação, com o limiar inicial e com o melhor limiar:

| ID | Configuração | Limiar 0,50 | Limiar 0,20 |
|---|---|---:|---:|
| AD1 | Árvore de decisão, profundidade 3 | 0,930 | 0,565 |
| AD2 | Árvore de decisão, profundidade 6 | 0,795 | 0,595 |
| RF1 | Random Forest, 100 árvores | 0,832 | 0,560 |
| **RF2** | **Random Forest, 300 árvores** | 0,850 | **0,558** |
| MLP1 | MLP, 16 unidades | 0,710 | 0,592 |
| MLP2 | MLP, 32 unidades | 0,767 | 0,665 |

| Referência simples | Custo médio |
|---|---:|
| Todos urgentes | 0,755 |
| Regra: sinal de segurança | 0,842 |
| Classe maioritária (nenhum urgente) | 0,980 |

O MLP2 atingiu as 1 000 iterações sem satisfazer o critério de convergência. O aviso está registado e analisado no notebook.

## Instalação

Requer **Python 3.12** (desenvolvido com a versão 3.12.4). Os comandos são para PowerShell, na raiz do projeto.

**1. Obter o projeto.** Se recebeste o ZIP, extrai-o, abre a pasta no terminal e passa ao passo 2. Caso contrário, clona o repositório:

```powershell
git clone https://github.com/BrunoVicente256/maintenance-request-triage.git; cd maintenance-request-triage
```

**2. Criar o ambiente virtual**

```powershell
py -3.12 -m venv .venv
```

**3. Instalar as dependências**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Biblioteca | Versão |
|---|---|
| NumPy | 2.3.5 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.0 |
| scikit-learn | 1.9.1 |
| ipykernel | 7.3.0 |

## Utilização

1. Abre a pasta do projeto no VS Code, com as extensões Python e Jupyter.
2. Abre `triagem_pedidos_manutencao.ipynb`.
3. Em **Select Kernel**, escolhe o ambiente `.venv`.
4. Clica em **Restart** e depois em **Run All**.

O modelo final é treinado e avaliado durante a execução, sem ficheiros auxiliares. Os caminhos são relativos, por isso os CSV têm de ficar na pasta `dados/`. A semente é 42 em todos os componentes que a aceitam.

## Estrutura do projeto

```text
├── triagem_pedidos_manutencao.ipynb   Notebook completo, com resultados
├── dados/
│   ├── treino.csv                     1 800 pedidos, com rótulo
│   ├── validacao.csv                  600 pedidos, com rótulo
│   ├── teste.csv                      600 pedidos, sem rótulo
│   └── rotulos_teste.csv              Rótulos do teste, associados por id_pedido
├── docs/
│   ├── Enunciado_Projeto.pdf          Enunciado em português
│   ├── Project_Assignment_EN.pdf      Enunciado em inglês
│   └── imagens/                       Figuras do notebook e selos deste README
├── requirements.txt                   Versões das bibliotecas
├── LICENSE                            Licença MIT do código
└── README.md
```

## Limitações

- **Muitos falsos alarmes.** O modelo sinaliza cerca de metade dos pedidos e, no teste, deixou passar 32 das 147 urgências.
- **Vantagem pequena.** Com limiar 0,20, a diferença entre a RF2 e a RF1, a AD1, a AD2 ou o MLP1 não é conclusiva (secção 9.8.1 do notebook).
- **Comparação limitada.** Seis configurações, cinco limiares e uma única semente.
- **Custo convencionado.** A relação de 4 para 1 é definida pelo enunciado. Com outra relação, o melhor limiar poderia ser diferente.
- **Dados simulados.** Os resultados não garantem o mesmo desempenho num campus real, e o modelo não foi validado para utilização operacional.

## Utilização de IA

O projeto foi desenvolvido pelo grupo. Usámos o **ChatGPT** e o **Claude** como apoio na compreensão do enunciado, na estrutura do notebook, na programação, na depuração e na revisão das interpretações.

Incorporámos sugestões de código e de texto no notebook. Serviram de ponto de partida e foram adaptadas ao nosso raciocínio e à nossa forma de programar. As decisões do trabalho, como a preparação dos dados, as configurações comparadas e a solução final, são da responsabilidade do grupo e estão justificadas no notebook.

Depois de o projeto estar feito, usámos também estas ferramentas numa revisão final. Serviu para verificar o trabalho e melhorar as conclusões e a execução das ideias que já tínhamos decidido, sem alterar os modelos nem a solução escolhida. Confirmámos os resultados executando o notebook de início a fim e comparando o cálculo das métricas com o exemplo do Anexo A do enunciado.

## Documentação

- [Enunciado do projeto](docs/Enunciado_Projeto.pdf) ([versão em inglês](docs/Project_Assignment_EN.pdf))
- [scikit-learn: prevenção de fuga de informação](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: escolha do limiar de decisão](https://scikit-learn.org/stable/modules/classification_threshold.html)

## Licença

O código e os textos do grupo são distribuídos sob a licença [MIT](LICENSE). Os dados da pasta `dados/` e os enunciados em `docs/` foram fornecidos pela docente e não estão abrangidos por esta licença.
