# Produção e Performance de uma Usina Solar Fotovoltaica (PSID 2093517)

Projeto avaliativo desenvolvido no **Módulo 1 — Ciência de Dados / Machine Learning e Visão Computacional (T4)**, aplicando engenharia de dados, análise exploratória, estatística e modelos supervisionados (Regressão e Classificação) sobre dados reais de telemetria industrial SCADA de uma usina solar fotovoltaica.

---

## 1. Descrição do Problema de Negócio e da Usina

Uma usina solar fotovoltaica perde receita silenciosamente quando ocorrem falhas parciais (fusíveis queimados, sujidade, sombreamento, desarme térmico ou cortes de rede), pois os inversores continuam operando em potência reduzida sem disparar alarmes críticos.

* **Planta analisada:** Usina Solar Fotovoltaica (`PSID 2093517`), composta por **20 inversores string de 125 kW** (1.500 V, 1 MPPT por inversor) e **2.975,70 kWp** de potência total instalada em módulos, com capacidades nominais individuais entre `113,36 kWp` e `155,87 kWp`.
* **Período de análise:** 01 a 31 de outubro de 2026 (amostragem a cada 5 minutos).
* **Objetivos do pipeline:**
  1. **Diagnóstico de Performance:** Integrar telemetria dos inversores e estação meteorológica, calcular o *Performance Ratio* (`PR`) e diagnosticar os inversores anômalos e eventos sistêmicos.
  2. **Modelo de Geração Esperada (Regressão):** Estimar quanto cada inversor saudável deveria gerar dado o clima, quantificando a energia perdida (`kWh`) e o prejuízo financeiro (`R$`).
  3. **Detector de Baixa Performance (Classificação):** Detectar automaticamente intervalos diurnos de 5 minutos com `PR < 0,70` (`baixa_performance = 1`) sem vazamento de dados.
  4. **Veredito de Negócio:** Avaliar os modelos sob uma matriz de custos assimétricos considerando a tarifa de energia (**R$ 0,50/kWh**), o custo de triagem remota de um Falso Positivo (**R$ 0,60/intervalo**) e o prejuízo médio empírico de um Falso Negativo (**R$ 1,49/intervalo**).

---

## 2. Bases de Dados e Instruções de Execução

### 2.1 Download dos Dados
Conforme diretrizes do repositório, os arquivos `.csv` brutos (~18 MB) não são versionados no GitHub (bloqueados via `.gitignore`).
* **Link para download dos dados originais:** [Repositório com os dados originais](https://github.com/Machine-Learning-Visao-Computacional-T4/Aulas/tree/main/Projeto%20Usina%20Solar)

* **Arquivos necessários na pasta raiz do projeto:**
  * `inversores_5min_out2026.csv` (91.626 registros brutos × 31 colunas — telemetria dos 20 inversores a cada 5 min).
  * `estacao_meteorologica_5min_out2026.csv` (8.969 registros brutos × 17 colunas — dados climáticos 24h a cada 5 min).
  * `usina_diario_out2026.csv` (31 registros × 25 colunas — resumo diário consolidado pelo SCADA).

### 2.2 Como Executar o Projeto
1. Clone este repositório e posicione os três arquivos `.csv` na pasta raiz:
   ```bash
   git clone https://github.com/wwsouzza/Modulo1_Projeto_Avaliativo-

   cd Modulo1_Projeto_Avaliativo-
   ```
2. Instale as dependências necessárias (Python 3.10+):
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
   ```
3. Execute o script principal (estruturado em 7 fases com blocos `# %%` compatíveis com VS Code Interactive / Jupyter ou execução direta via terminal):
   ```bash
   python projeto_usina_solar.py
   ```
   *Todas as operações estocásticas utilizam `RANDOM_STATE = 42` para reprodutibilidade integral.*

---

## 3. Dicionário de Dados Utilizado

### 3.1 Variáveis Principais do SCADA (Tabelas Integradas)
| Coluna | Origem | Unidade | Descrição |
| :--- | :--- | :---: | :--- |
| `PSKEY` | Inversores | — | Identificador único do inversor (`PSID_tipo_caixa_endereço`, ex.: `2093517_1_9_3`) |
| `DEVICETIME` | Ambas | — | Data e hora local da leitura (`AAAA-MM-DD HH:MM:SS`) |
| `TOTALACTIVEPOWER` | Inversores | W | Potência ativa instantânea entregue à rede |
| `TODAYYIELD` | Inversores | Wh | Energia acumulada gerada no dia pelo inversor |
| `DAILYYIELDTHEORETICAL` | Inversores | Wh | Energia teórica acumulada no dia (`kWp × irradiação`) |
| `MPPT1VOLTAGE` / `MPPT1CURRENT` | Inversores | V / A | Tensão e corrente DC na entrada do MPPT |
| `INTERNALAIRTEMPERATURE` | Inversores | °C | Temperatura interna do ar no gabinete do inversor |
| `ARRAYINSULATIONRESISTANCE` | Inversores | kΩ | Resistência de isolamento do arranjo fotovoltaico |
| `GRIDFREQUENCY` | Inversores | Hz | Frequência da rede elétrica |
| `SLOPETRANSIENTIRRADIATION` | Estação | W/m² | Irradiância instantânea no plano inclinado dos módulos (POA) |
| `TRANSIENTHORIZONTALIRRADIATION` | Estação | W/m² | Irradiância instantânea no plano horizontal (GHI) |
| `SLOPEDAILYIRRADIATION` | Estação | Wh/m² | Irradiação acumulada no dia no plano dos módulos |
| `AMBIENTTEMPERATURE` | Estação | °C | Temperatura ambiente do ar |
| `TEMPPVMODULE` | Estação | °C | Temperatura na parte traseira do módulo de referência |
| `WINDSPEED` | Estação | m/s | Velocidade do vento |
| `DAILYYIELDOFPLANT` / `PLANTPR` | Resumo Diário | Wh / 0–1 | Energia diária e Performance Ratio diário calculados pelo SCADA |

### 3.2 Colunas Calculadas (Feature Engineering — Fase 3)
| Coluna | Fórmula / Regra de Negócio | Unidade |
| :--- | :--- | :---: |
| `potencia_instalada_kwp` | Mediana de `DAILYYIELDTHEORETICAL ÷ SLOPEDAILYIRRADIATION` por inversor (para `SLOPEDAILYIRRADIATION > 500 Wh/m²`) | kWp |
| `potencia_ativa_kw` | `TOTALACTIVEPOWER ÷ 1000` | kW |
| `pr_intervalo` | `potencia_ativa_kw ÷ (potencia_instalada_kwp × SLOPETRANSIENTIRRADIATION ÷ 1000)` na janela diurna (`SLOPETRANSIENTIRRADIATION >= 200 W/m²`) | 0 a 1 |
| `baixa_performance` | `1` se `pr_intervalo < 0,70`; `0` caso contrário (variável-alvo da classificação) | 0 ou 1 |
| `hora_decimal` | `hora + minuto ÷ 60` extraído de `DEVICETIME` | h |

### 3.3 Validação Cruzada da Energia e do Performance Ratio (Item 3.4)

A validação cruzada compara os resultados calculados a partir da telemetria dos inversores com os indicadores oficiais consolidados pelo SCADA.
Foram utilizados dois métodos independentes para estimar a energia diária da usina:
'Método A' — Contador TODAYYIELD: utiliza o maior valor diário de TODAYYIELD de cada inversor e soma os valores dos inversores. Como o contador está em Wh, o resultado é convertido para kWh.
'Método B' — Integração da Potência Ativa: calcula a energia de cada intervalo pela multiplicação da potência ativa em kW pelo intervalo de 5 minutos (5/60 hora), somando os resultados diariamente.

Uma melhoria importante nesta etapa foi utilizar diretamente a base df_inv para os dois métodos de energia, em vez da base integrada df_merged. Dessa forma, as leituras dos inversores não são descartadas apenas por não possuírem correspondência exata de horário na estação meteorológica.
A energia oficial DAILYYIELDOFPLANT, disponibilizada pelo SCADA em Wh, é convertida para kWh antes da comparação, garantindo compatibilidade entre as unidades.
Para a validação do Performance Ratio diário, a irradiação no plano dos módulos é integrada separadamente a partir da estação meteorológica, formando a variável HSP_POA_KWH_M2. O PR calculado é obtido pela relação entre a energia diária estimada pelo Método B e o produto da potência instalada total pela irradiação diária:
$$PR = \frac{\text{Energia diária (kWh)}}{\text{Potência instalada (kWp)} \times \text{HSP (kWh/m}^2\text{)}}$$
O resultado é comparado ao indicador oficial PLANTPR do SCADA.
Premissa operacional: o Método B considera que cada registro de potência representa um intervalo de 5 minutos. A presença de intervalos ausentes ou irregulares pode afetar a estimativa de energia e deve ser considerada na interpretação dos resultados.

## 4. Resumo Executivo para a Diretoria

### 4.1 Principais Achados da EDA, Limpeza e Integração (Fases 1 a 3)
* **Saneamento e Auditoria de Telemetria SCADA:** Remoção do rodapé textual da estação (`8969 row(s) affected`), conversão de espaços em branco (`' '`) para `NaN` nativo (53.814 células na estação e 458.130 nos inversores), exclusão de colunas vazias/constantes e de `PRADIATIONH` (sem documentação oficial), ordenação cronológica ascendente, eliminação de duplicatas (89 na estação e 1.086 nos inversores), tratamento de estouros de registrador (`2.147.483.647 W` na potência e `3.276,7 °C` nas temperaturas) e zeramento do ruído noturno do piranômetro (`20h00` às `04h55`). A reconstrução da potência ativa foi feita fisicamente pela razão $\Delta E / \Delta t$ real do contador `TODAYYIELD` (somente para lacunas $\le 15\text{ min}$ e sem *reset* do contador), com *fallback* em `TOTALDCPOWER × 0,98` para lacunas maiores e rastreabilidade integral via coluna de auditoria `ORIGEM_POTENCIA`.
* **Anomalias Físicas e Segurança Elétrica (`eda_fase1_complementar.png`):** O diagnóstico visual em escala logarítmica identificou **252 leituras de resistência de isolamento (`ARRAYINSULATIONRESISTANCE`) abaixo do limite crítico de segurança de 20 kΩ** (mínimo de **6,00 kΩ** e média de **10,81 kΩ**), todas concentradas exclusivamente no inversor **`2093517_1_2_1`** durante o início da manhã (`06:25` às `08:30`), mantendo a potência ativa travada em **0,00 W** por atuação da proteção elétrica.
* **Integração e Desbalanceamento Natural:** A junção (`inner join` em `DEVICETIME`) consolidou **90.300 leituras** (com apenas 240 registros órfãos em 12 timestamps ausentes na estação). Na janela diurna (`irradiância >= 200 W/m²`, total de **53.880 registros**), **8,23% (4.434 intervalos)** operam em baixa performance (`baixa_performance = 1`), enquanto **91,77% (49.446 intervalos)** operam normalmente (`0`).
* **Validação Cruzada:** A validação compara dois métodos de estimativa da energia diária — contador acumulado TODAYYIELD e integração da potência ativa em intervalos de 5 minutos — com a energia oficial DAILYYIELDOFPLANT do SCADA. Nesta versão, os métodos de energia utilizam diretamente os registros dos inversores (df_inv), evitando a perda de leituras sem correspondência temporal na estação meteorológica. Também foi padronizada a unidade de energia, convertendo os valores oficiais do SCADA de Wh para kWh antes das comparações. O PR diário calculado é confrontado com o PLANTPR oficial, utilizando a irradiação diária integrada da estação meteorológica.

#### Resultados da Validação Cruzada — Item 3.4

| Indicador | Resultado |
| :--- | :---: |
| Potência instalada total estimada | 2.975,70 kWp |
| Erro médio absoluto — Método A (`TODAYYIELD`) | 0,00% |
| Erro médio absoluto — Método B (`Potência × 5 min`) | 1,00% |
| Diferença média absoluta — PR calculado vs. `PLANTPR` | 0,0145 |
| Quantidade de dias utilizados na validação | 31 |


![Análise Exploratória Inicial (Fase 1)](eda_fase1.png)

![Diagnóstico Complementar de Operação (Fase 1)](eda_fase1_complementar.png)

![Distribuição da Variável Alvo (Fase 3)](fase3_alvo_desbalanceamento.png)

### 4.2 Diagnóstico de Performance e Inversores Críticos (Fase 4)
* **Inversores com Maior Degradação e Falhas de Isolamento Identificadas:**
  1. **`2093517_1_2_1` (falha de isolamento CC — 652,43 kWh / R$ 326,21 perdidos | Disponibilidade: 96,92%): apresentou resistência de isolamento abaixo de 20 kΩ (252 ocorrências entre 05/10 e 27/10, mínimo de 6,00 kΩ e média de 10,81 kΩ), além de intervalos com potência zerada. O padrão exige investigação da isolação do circuito CC; a causa específica deve ser confirmada em campo.
  2. **`2093517_1_4_2` (PR mensal: 0,70 | 2.413,11 kWh / R$ 1.206,56 perdidos): apresentou 1.849 intervalos de baixa performance. O início da ocorrência foi identificado em 12/10/2026; portanto, não deve ser descrito como degradação presente durante praticamente todo o mês. A persistência após essa data justifica investigação operacional, sem concluir uma causa física apenas pelo PR.
  3. **`2093517_1_7_3` (PR mensal: 0,75 | 981,18 kWh / R$ 490,59 perdidos): apresentou 637 intervalos anômalos, associados á possível sujidade. Foi realizada provavelmente uma limpeza em 20/10/2026. A avaliação do efeito da intervenção deve comparar o PR antes e depois da possível limpeza e considerar irradiância, temperatura do módulo e condições meteorológicas. A comparação temporal, por si só, representa evidência de associação, não prova causalidade.
  4. **`2093517_1_9_3` (maior prejuízo estimado — 2.974,41 kWh / R$ 1.487,20 perdidos | Disponibilidade: 89,83%): apresentou 358 intervalos críticos, com quedas abruptas de potência e desligamentos mesmo sob alta irradiância. O padrão é compatível com a hipótese de desarme intermitente ou falha de string/fusível, ainda dependente de confirmação em campo. Não foram identificados, nesta análise, dados que permitam relacionar diretamente os desligamentos à temperatura. Assim, essa variável não pode ser apontada como causa da falha sem evidências adicionais, como registros de alarmes térmicos e temperaturas internas nos momentos das ocorrências.
  ![Evidência de que a falha do inversor 1_9_3 não é térmica](fase4_evidencia_temperatura_1_9_3.png)

* **Evento Sistêmico na Usina:** O mapa de calor diário e a dispersão diária (`r = 0,990`) evidenciaram quedas simultâneas de `PR` em todos os 20 inversores em dias específicos (como `11/10` e `25/10`), caracterizando limitações externas de rede (*curtailment*).

![Matriz de Correlação de Pearson](<fase4_Matriz de Correlação de Pearson.png>)

![Dispersão Irradiância vs. Potência Ativa](fase4_baixa_performance.png)

![Energia Diária vs. Irradiação Diária](fase4_energia_vs_irradiacao_diaria.png)

![Mapa de Calor do PR Diário por Inversor](fase4_mapa_de_Calor.png)

![Perfil Horário do PR dos 20 Inversores](fase4_pr_todos_20_cores.png)

#### Correlação × Causalidade

A análise da matriz de Pearson demonstra que **correlação estatística não implica causalidade direta**:

1. **Variável de confusão (Temperatura × Potência):** Embora a temperatura do módulo apresente correlação positiva com a potência ativa nos dados agregados, o calor não *causa* maior geração — ambos aumentam simultaneamente porque dependem da **irradiância solar** (fisicamente, temperaturas elevadas reduzem a eficiência do painel).
2. **Isolamento de causa raiz:** Quedas de geração observadas em dias quentes ou ensolarados não são causadas pelo clima quando analisadas por inversor; eventos como a sujidade no `1_7_3` (resolvida na limpeza de 20/10), a degradação no `1_4_2` (iniciada em 12/10) e o *curtailment* (11/10 e 25/10) exigem cruzamento temporal e operacional para não confundir coincidência estatística com causa física.

### 4.3 Quantificação de Energia e Receita Perdidas — Regressão (Fase 5)

> **Resumo Executivo (Fase 5):**
> * **Modelo Campeão:** **DecisionTreeRegressor (max_depth=12)**, treinado estritamente em intervalos saudáveis apenas com variáveis climáticas, temporais e nominais (**MAE = 0,88 kW**, **RMSE = 1,59 kW**, **R² = 1,00** no teste).
> * **Energia Total Perdida em Outubro/2026:** **13.202,58 kWh** (nos 4.434 intervalos diurnos de baixa performance).
> * **Prejuízo Financeiro Direto:** **R$ 6.601,29** (considerando tarifa de R$ 0,50/kWh).
> * **Custo Unitário Empírico de Falha Não Detectada (FN):** **R$ 1,49/intervalo** (média de **2,978 kWh** perdidos por ocorrência).

#### Desempenho Comparativo dos Regressores (Conjunto de Teste)

| Modelo | MAE (kW) | RMSE (kW) | R² | Papel na Análise |
| :--- | :---: | :---: | :---: | :--- |
| DummyRegressor (mean) | 30,66 | 34,48 | 0,00 | Piso de referência (média constante) |
| KNeighborsRegressor (K=3, Padronizado) | 1,19 | 2,00 | 1,00 | Boa aderência após escalonamento |
| **DecisionTreeRegressor (max_depth=12)** | **0,88** | **1,59** | **1,00** | **Modelo campeão (menor erro e controle de overfitting)** |

#### Concentração das Perdas Financeiras por Inversor

Três inversores respondem por **48,2% (R$ 3.184,35)** de todo o prejuízo mensal da usina:

| Inversor (PSKEY) | Intervalos Anômalos | Energia Perdida (kWh) | Prejuízo (R$) | Participação |
| :--- | :---: | :---: | :---: | :---: |
| **2093517_1_9_3** | 358 | 2.974,41 kWh | R$ 1.487,20 | 22,5% |
| **2093517_1_4_2** | 1.849 | 2.413,11 kWh | R$ 1.206,56 | 18,3% |
| **2093517_1_7_3** | 637 | 981,18 kWh | R$ 490,59 | 7,4% |
| **Demais 17 inversores** | 1.590 | 6.833,88 kWh | R$ 3.416,94 | 51,8% |
| **Total da Usina (20 inv.)** | **4.434** | **13.202,58 kWh** | **R$ 6.601,29** | **100,0%** |

### 4.4 Detecção Automática de Baixa Performance — Classificação (Fase 6)

> **Resumo Executivo (Fase 6):**
> * **Modelo Campeão:** **DecisionTreeClassifier (max_depth=8)**, superando o KNN tanto em `F1-Score` (**0,82 vs. 0,77**) quanto em precisão (**0,71 vs. 0,63**), com **150 alarmes falsos a menos** e regras físicas diretamente interpretáveis.
> * **Estratégia Anti-Vazamento e Balanceamento:** Divisão estratificada 80/20 preservando o conjunto de teste intacto (**10.776 registros**, com **8,23%** de baixa performance) e aplicação de **RandomUnderSampler (random_state=42)** exclusivamente no treino (**7.094 amostras**, 50%/50%).
> * * **Pré-processamento Encapsulado (`ColumnTransformer`):** Tanto o `OneHotEncoder` (`PSKEY`) quanto o `StandardScaler` (nas variáveis contínuas do KNN) são ajustados exclusivamente dentro dos pipelines após a divisão treino/teste, eliminando qualquer vazamento de categorias ou escalas pré-split.

![Matrizes de Confusão (Fase 6)](fase6_matrizes_confusao.png)

#### Desempenho Comparativo no Conjunto de Teste Intacto (10.776 intervalos)

| Modelo | Acurácia | Precisão (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) | VN | FP (Alarmes Falsos) | FN (Falhas Perdidas) | VP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Most Frequent) | 0,92 | 0,00 | 0,00 | 0,00 | 9.889 | 0 | 887 | 0 |
| KNN (K=5, Padronizado) | 0,95 | 0,63 | 0,99 | 0,77 | 9.374 | 515 | 10 | 877 |
| **Árvore de Decisão (max_depth=8)** | **0,97** | **0,71** | **0,99** | **0,82** | **9.524** | **365** | **10** | **877** |

#### Análise de Overfitting e Justificativa da Profundidade Escolhida

A análise da curva de otimização entre treino e teste mostra que a Árvore de Decisão mantém desempenho estável nas profundidades menores e intermediárias.

| Profundidade | F1 Treino | F1 Teste | Diferença |
| :---: | :---: | :---: | :---: |
| 2 | 0,81 | 0,80 | 0,01 |
| 4 | 0,80 | 0,81 | -0,01 |
| 6 | 0,81 | 0,82 | -0,00 |
| **8** | **0,82** | **0,82** | **-0,00** |
| 12 | 0,84 | 0,83 | 0,01 |
| Sem limite | 0,85 | 0,84 | 0,02 |

Até `max_depth=8`, não há diferença relevante entre o desempenho de treino e teste, indicando boa capacidade de generalização. A partir de `max_depth=12`, começa a aparecer uma pequena vantagem do desempenho no treino, que aumenta na árvore sem limite de profundidade. Esse comportamento sugere uma tendência inicial de overfitting, ainda que de baixa magnitude.

A configuração `max_depth=8` foi selecionada por oferecer um equilíbrio entre desempenho preditivo e complexidade. Seu F1-score de 0,82 no teste é próximo dos resultados obtidos pelas árvores mais profundas, que alcançaram 0,83 (`max_depth=12`) e 0,84 (`max_depth=None`).

O ganho de desempenho das árvores mais complexas é relativamente pequeno diante do aumento da profundidade e da quantidade potencial de regras. Por isso, optou-se pela profundidade 8, que mantém recall de 0,99, boa precisão e maior simplicidade para interpretação operacional.

Dessa forma, a escolha não foi baseada exclusivamente no maior F1-score, mas na relação entre desempenho no teste, estabilidade entre os conjuntos e interpretabilidade do modelo.

### Análise Complementar — Escolha do K no KNN

A análise dos valores de K demonstra que K=1 apresenta uma pequena diferença entre o F1-score de treino (0,80) e teste (0,78), sugerindo uma possível tendência de sobreajuste. Já K=3 alcança o maior F1-score no teste (0,79), enquanto K=5 apresenta F1-score de 0,77 e recall de 0,99.
Embora K=3 tenha apresentado desempenho ligeiramente superior no teste, optou-se por K=5 como uma alternativa de equilíbrio entre desempenho e estabilidade da classificação. O uso de cinco vizinhos também reduz a sensibilidade a observações isoladas em comparação com K=1.


#### Interpretabilidade do Modelo Campeão (Árvore de Decisão)

Visualização dos primeiros níveis da **Árvore de Decisão (`max_depth=8`)**, ilustrando as regras de decisão baseadas nas condições meteorológicas e temporais para classificar eventos de baixa performance:

![Árvore de Decisão - Fase 6](fase6_arvore_decisao.png)

---

### 4.5 Avaliação Financeira e Decisão de Negócio (Fase 7)

Para traduzir métricas estatísticas em decisão operacional para a equipe de O&M, os erros de classificação no conjunto de teste foram ponderados pelos custos assimétricos reais da operação:
* **Custo de Falso Negativo (`FN` — falha não detectada):** **R$ 1,49/intervalo** (valor empírico extraído da Fase 5: média de **2,978 kWh** perdidos por ocorrência a R$ 0,50/kWh).
* **Custo de Falso Positivo (`FP` — alarme falso):** **R$ 0,60/intervalo** (custo operacional de triagem remota pela equipe de monitoramento).

#### Impacto Financeiro Comparativo no Conjunto de Teste

| Modelo | FP | FN | Custo FP (R$) | Custo FN (R$) | Custo Total (R$) | Economia vs. Baseline (R$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Most Frequent) | 0 | 887 | R$ 0,00 | R$ 1.320,56 | R$ 1.320,56 | R$ 0,00 |
| KNN (K=5, Padronizado) | 515 | 10 | R$ 309,00 | R$ 14,89 | R$ 323,89 | R$ 996,67 (75,5%) |
| **Árvore de Decisão (max_depth=8)** | **365** | **10** | **R$ 219,00** | **R$ 14,89** | **R$ 233,89** | **R$ 1.086,67 (82,3%)** |

#### Análise de Sensibilidade ao Custo de Alarme Falso (`FP`)

| Modelo | Custo FP = R$ 0,30 | Custo FP = R$ 0,60 (Base) | Custo FP = R$ 1,20 |
| :--- | :---: | :---: | :---: |
| Baseline (Most Frequent) | R$ 1.320,56 | R$ 1.320,56 | R$ 1.320,56 |
| KNN (K=5, Padronizado) | R$ 169,39 | R$ 323,89 | R$ 632,89 |
| **Árvore de Decisão (max_depth=8)** | **R$ 124,39** | **R$ 233,89** | **R$ 452,89** |

#### Recomendação Executiva para Produção

1. **Modelo Recomendado:** Implantar a **Árvore de Decisão (`max_depth=8`)** como motor de alerta em tempo real. Ela captura **98,9% das anomalias** (`877` de `887` ocorrências no teste), reduz o custo operacional em **82,3%** frente à operação sem modelo, mantém a liderança em todos os cenários da análise de sensibilidade e entrega regras físicas auditáveis (`MPPT1VOLTAGE`, `TEMPPVMODULE`, `WINDSPEED`) diretamente aos engenheiros de campo.
2. **Plano de Ação Imediato em Campo:** Priorizar inspeção física nos inversores **`2093517_1_2_1`** (queda crítica de resistência de isolamento para **6,0 kΩ**, muito abaixo do limite seguro de 20 kΩ, com 252 ocorrências e potência zerada), **`2093517_1_9_3`** (indisponibilidade severa e maior prejuízo financeiro: **R$ 1.487,20**) e **`2093517_1_4_2`** (1.849 intervalos de baixa performance e **R$ 1.206,56** de perda).

![Composição de Custos Operacionais (Fase 7)](fase7_custo_operacional.png)

## 5. Limitações do Estudo e Próximos Passos

Para transparência metodológica na interpretação dos resultados e evolução do sistema rumo ao ambiente de produção, destacam-se as seguintes premissas e limitações:

* **Janela Temporal Restrita e Validação de Linha de Base:** A análise compreende exclusivamente os 31 dias de outubro de 2026, sem cobertura de variações sazonais anuais. A modelagem supervisionada foi avaliada por divisão aleatória estratificada (`80/20`) como linha de base; a validação temporal (*out-of-time*) e a recalibração multi-sazonal constituem os próximos passos obrigatórios antes do *deploy*.
* **Sensibilidade à Qualidade dos Sensores SCADA:** Os cálculos de *Performance Ratio* (`PR`) e geração esperada dependem diretamente da calibração do piranômetro (`SLOPETRANSIENTIRRADIATION`) e dos sensores de temperatura e isolação do SCADA.
* **Distinção entre Perda Técnica e Restrições Externas (*Curtailment*):** Eventos sistêmicos de corte de geração impostos pela rede elétrica (como os observados em `11/10` e `25/10`) reduzem o `PR` global da planta e podem gerar alertas operacionais caso não sejam cruzados com sinais de despacho da concessionária.
* **Agrupamento por Eventos e Validação em Campo:** O detector atual classifica intervalos individuais de 5 minutos; em produção, recomenda-se consolidar intervalos consecutivos em **eventos operacionais** para abertura única de ordem de serviço, seguida de inspeção termográfica e curva I-V em campo para confirmação física das anomalias.
* **Natureza Estimativa dos Valores Financeiros:** Os montantes em reais (`R$ 6.601,29` de perda estimada e `R$ 1.086,67` de economia no conjunto de teste) representam projeções técnicas baseadas em tarifa média (`R$ 0,50/kWh`) e custo unitário estimado de triagem (`R$ 0,60`), não constituindo auditoria contábil de faturamento.