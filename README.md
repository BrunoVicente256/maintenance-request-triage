# Maintenance Request Triage

Projeto académico de Inteligência Artificial dedicado à classificação
de pedidos de manutenção de um campus como urgentes ou não urgentes.

O sistema utiliza informação disponível no registo do pedido para
produzir uma recomendação de apoio à triagem humana.

## Objetivo

Comparar árvores de decisão, Random Forest e redes neuronais MLP,
considerando que um falso negativo tem um custo quatro vezes superior
ao de um falso positivo.

O principal critério de seleção é:

```text
Custo médio = (4 × FN + FP) / N
```

São também avaliados accuracy, precision, recall, F1, matriz de confusão
e taxa de sinalização.

## Dados e protocolo

Os dados são simulados e foram fornecidos pela docente.

| Conjunto | Pedidos | Finalidade |
|---|---:|---|
| Treino | 1 800 | Exploração, preparação e aprendizagem |
| Validação | 600 | Comparação e seleção da configuração e do limiar |
| Teste | 600 | Avaliação final após fixar as escolhas |

Os rótulos de teste são fornecidos separadamente em
`data/rotulos_teste.csv` e serão associados através de `id_pedido`.

Durante a comparação, a imputação, a codificação e a padronização
são ajustadas apenas no treino. O identificador e a variável-alvo
não são utilizados como atributos de entrada.

## Estado do projeto

- [x] Auditoria e análise exploratória.
- [x] Cinco figuras e experiência de imputação.
- [x] Preparação dos dados através de pipelines.
- [x] Avaliação de três referências simples.
- [x] Treino de seis configurações e comparação com limiar 0,50.
- [x] Comparação dos cinco limiares na validação.
- [x] Seleção final e análise de erros.
- [x] Ajuste em treino + validação e avaliação final.
- [ ] Relatório.
- [ ] Revisão da reprodutibilidade e entrega (ZIP).

## Resultados

A solução selecionada na validação foi a Random Forest RF2
(300 árvores, profundidade máxima 6) com limiar 0,20.

| Métrica | Validação | Teste |
|---|---:|---:|
| Custo médio | 0,558 | 0,537 |
| Recall | 0,735 | 0,782 |
| Precision | 0,376 | 0,372 |
| F1 | 0,498 | 0,504 |
| Taxa de sinalização | 0,478 | 0,515 |
| Falsos negativos | 39 | 32 |
| Falsos positivos | 179 | 194 |

O modelo deteta a maioria das urgências, mas produz muitos falsos
alarmes, pelo que a triagem humana continua a ser necessária.

O MLP2 atingiu 1 000 iterações sem satisfazer o critério de convergência;
o aviso está registado no notebook.

## Organização

| Caminho | Conteúdo |
|---|---|
| `Triagem de pedidos de manutenção.ipynb` | Notebook principal |
| `data/` | Dados originais e rótulos de teste |
| `docs/` | Enunciados do projeto |
| `report/` | Relatório, quando disponível |
| `requirements.txt` | Dependências Python |
| `.gitignore` | Exclusões do controlo de versões |

## Execução

Ambiente utilizado no desenvolvimento: Python 3.12.4.

1. Clonar o repositório e abrir a pasta no VS Code.
2. Criar um ambiente virtual:

   ```powershell
   py -3.12 -m venv .venv
   ```

3. Instalar as dependências:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Abrir o notebook e selecionar o interpretador de `.venv` como kernel.
5. Reiniciar o kernel e executar todas as células pela ordem apresentada.

Os caminhos dos dados são relativos à pasta principal do projeto.
Os rótulos de teste devem permanecer reservados para a avaliação final.

## Colaboração

- Obter as alterações mais recentes antes de começar a trabalhar.
- Coordenar a edição do notebook para evitar alterações simultâneas.
- Criar commits com descrições claras das alterações.
- Preservar os CSV originais.
- Registar experiências e avisos, incluindo resultados desfavoráveis.
- Todos os elementos devem compreender o trabalho completo.

## Equipa

- Bruno Rafael Gomes Vicente — 55300
- Daniel Fernando Chiriboga Jimenez — 53566
- Vasco Maria Rodrigues Trindade — 53698

As contribuições individuais serão detalhadas no relatório.

## Utilização de IA

Foi utilizado o ChatGPT para apoiar a compreensão do enunciado,
a estruturação do notebook, a programação, a depuração e a revisão
das interpretações.

Foi utilizado o Claude para escrever o código e os textos das secções
do notebook e rever o estado do projeto.

As sugestões incorporadas foram verificadas através da execução das
células, inspeção das saídas e comparação dos cálculos das métricas com
o exemplo do enunciado.

O grupo é responsável pela revisão, correção e compreensão do trabalho.
Esta declaração será atualizada de acordo com a utilização efetiva.

## Documentação

Os requisitos e o protocolo experimental encontram-se nos enunciados
da pasta `docs/`. O projeto é académico e não foi
validado para utilização operacional.