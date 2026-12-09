# Modulo1_Projeto_Avaliativo-
Avaliação da produção e Performance de uma Usina Solar Fotovoltaica. O projeto consiste na diagnóstico da performance, um modelo de geração esperada e um detector de baixa performance da usina. 

============================================================================================
# Achados da Análise Exploratória - fase 1 (fase/EDA)
============================================================================================

1- Diagnóstico inicial na carga dos aarquivos:

1.1- O arquivo da estação metereológica tem a última linha com somente texto, como podemos verificar no print das últimas duas linhas:
== DIAGNÓSTICO 1: RODAPÉ TEXTUAL NA ESTAÇÃO METEOROLÓGICA ==
Últimas 2 linhas de estacao_meteorologica_5min_out2026.csv sem skipfooter:
                     PSKEY           DEVICETIME  SLOPETRANSIENTIRRADIATION
8968         2093517_5_5_2  2026-10-01 00:00:00                     0.2535
8969  8969 row(s) affected                  NaN                        NaN

1.2- Verificou-se espaços em branco lidos como texto nos arquivos Estação Meterológica e Inversores, conforme a seguir:
Total de células com espaço em branco (' ') não detectadas como NaN:
  - Estação Meteorológica: 53814 células (ex.: UUID = ' ')
  - Inversores: 458130 células (ex.: UUID = ' ')

1.3- Confirmada a ordenação decrescente das datas imprimindo as datas das primeiras e ultimas linhas dos arquivos Usina Diário e Inversores:
Usina Diário -> Primeira linha: 31/10/2026 | Última linha: 01/10/2026
Inversores   -> Primeira linha: 2026-10-31 18:35:00 | Última linha: 2026-10-01 06:25:00

4- Foram corrigidos os arquivos com os achados dos itens 1.1 e 1.2, para que tenhamos uma melhor descritiva:
Última linha de df_meteo_raw agora (sem o rodapé): [{'PSKEY': '2093517_5_5_2', 'DEVICETIME': '2026-10-01 00:00:00', 'SLOPETRANSIENTIRRADIATION': 0.2535}]
Células com espaço em branco (' ') restantes em Inversores: 0

2- Dimensões e Qualidade dos dados(Dados corrigidos)

2.1 - Arquivo Usina Diário:

	                            Linhas	    Colunas
usina_diario_out2026.csv	      31	      25

Não foram encontrados valores nulos explicitos, mas 10 colunas estão sem valores e PRADIATIONH sem descrição na documentação do fabricante.

2.2 - Arquivo Estação Metereológica:

	                                         Linhas	    Colunas
estacao_meteorologica_5min_out2026.csv	      8.969	      17

Colunas com valores nulos:
                               Tipo  Nulos  Nulos (%)
TOTALHORIZONTALIRRADIATION  float64   8969     100.00
TOTALSLOPEIRRADIATION       float64   8969     100.00
SLOPETRANSIENTIRRADIATION   float64     52       0.58
TEMPPVMODULE                float64    178       1.98
WINDSPEED                   float64    133       1.48
UUID                        float64   8969     100.00
DEVICENAME                  float64   8969     100.00
DEVFAULTSTATUS              float64   8969     100.00
COMMUNICATIONDEVSN          float64   8969     100.00

2.3 - Arquivo Estação Metereológica:

	                             Linhas	    Colunas
inversores_5min_out2026.csv	     91.626	      31

Colunas com valores nulos:
                           Tipo  Nulos  Nulos (%)
INTERNALAIRTEMPERATURE  float64   1377        1.5
MPPT1VOLTAGE            float64    457        0.5
TOTALACTIVEPOWER        float64    729        0.8
UUID                    float64  91626      100.0
DEVICENAME              float64  91626      100.0
DEVFAULTSTATUS          float64  91626      100.0
DEVSTATUS               float64  91626      100.0


3- Análise estatística Descritiva dos arquivos e Visuais nos gráficos da EDA

3.1 Possíveis estouros dos resgistradores (valores impossíveis):

    - TOTALACTIVEPOWE - 14 ocorrências com valores não possíveis (2.147..483.647 W), possível fim de escala
    - AMBIENTEMPERATURE -  6 ocorrências com valores não possíveis (3.276,7 C), possível fim de escala
    - INTERNALTEMPERATURE - 11 ocorrências com valores não possíveis (3.276,7 C), possível fim de escala
    - SLOPETRANSIENTIRRATION - 9 ocorrências com valores não possíveis (2.525,6W/m2),. Possível problema no sensor.

3.2 Análise dos gráficos 

3.3.1 - Gráficos eda_fase1.png

- Histograma da Distribuição da Irradiância na Horizontal: MoMostrou que a maioria das leituras fica bem perto de 0 (porque a estação meteorológica fica ligada à noite inteira). Também revelou alguns valores absurdos acima de 2.000 W/m2 (bem maior que a mediana), provando a necessidade de limpeza.

- Gráfico de linha no tempo da Energia Diária gerada na Usina: Mostrou a variação da produção ao longo dos 31 dias de outubro. Em dias ensolarados a usina chegou perto de 19  MWh, enquanto em dias fechados e chuvosos caiu para menos de 4 MWh.

- Curvas comparando um dia de sol com um dia nublado: Comparando um dia de sol (06/10) com um dia nublado (04/10), vimos que no dia de sol a radiação desenha uma curva não acentuada e simétrica do amanhecer ao entardecer (com um pico, provalvemete um erro). Já no dia nublado, a curva fica baixa e bastante volatil, provalvemente por causa da passagem das nuvens.

- Boxplot da Potência Ativa por Inversor: Compara os 20 equipamentos lado a lado. Ficou visível que os inversores atingem um teto travado em 125.000 W (limite máximo) e que alguns inversores têm uma caixa mais baixa que os outros, indicando diferenças na quantidade de painéis conectados ou possíveis problemas de geração.

3.3.2 - Gráficos eda_fase1_complementar.png

- Boxplot da Temperatura Interna por Inversor: Mostrou que 19 inversores trabalham em temperaturas parecidas, mas o inversor 9_3  esquenta muito mais que todos os outros, ultrapassando os 80 °C`.

- Performance Diária da Usina: Mostrou que a eficiência diária da usina costuma ficar estável entre 0,78 e 0,84, mas sofreu duas quedas bruscas abaixo de 0,65 exatamente nos dias 11/10 e 25/10, sinalizando um evento que afetou a usina inteira nessas duas datas.

- Escala Logaritmica da resistência de Isolamento do Arranjo: Usando escala logarítmica para conseguir enxergar eventos raros, o gráfico mostrou que a usina opera normalmente entre 38 kΩ e 59 kΩ, mas revelou um pequeno grupo de leituras abaixo da linha vermelha de segurança (20 k), chegando a 6–8 kΩ), indicando falha de isolamento elétrico.


============================================================================================
# Tratamento e Limpeza dos dados - fase2 (fase/data-prep)
============================================================================================


Com os problemas mapeados na Fase 1, foi executado um pipeline de limpeza e reconstrução física dos dados, preservando os DataFrames brutos (_raw).

## 2.1 Resumo das Decisões e Ações Executadas

1. Remoção de Colunas Irrelevantes ou Vazias:
   Foram descartadas colunas 100% nulas (`UUID`, `DEVICENAME`, `DEVFAULTSTATUS`, `DEVSTATUS`, `COMMUNICATIONDEVSN`, `TOTALHORIZONTALIRRADIATION`, `TOTALSLOPEIRRADIATION`), colunas constantes (`PSID`, `PSKEY` único da estação/usina), medidores de fronteira zerados na tabela diária e a coluna `PRADIATIONH` (sem definição no dicionário oficial do SCADA).

2. Padronização Temporal e Remoção de Duplicatas:
   - Todas as datas e horários foram convertidos para `datetime` e reordenados em **ordem cronológica crescente** (`01/10/2026` a `31/10/2026`), requisito indispensável para cálculos de variação temporal e interpolações.
   - Foram eliminados registros duplicados exatos por carimbo de tempo: 89 duplicatas na estação meteorológica e 1.086 duplicatas nos inversores e mantidos os primeiros.

3. Tratamento de Códigos de Erro, Ruído Noturno e Sensores Travados:
   - Estouro de registrador e picos impossíveis:** Leituras de `2.147.483.647 W` em `TOTALACTIVEPOWER` (14 ocorrências), `3.276,7 °C` em `INTERNALAIRTEMPERATURE` (11 ocorrências) e `AMBIENTTEMPERATURE` (6 ocorrências), além de picos espúrios de irradiância `> 1.500 W/m²` (9 ocorrências, até `2.525,69 W/m²`), foram convertidos em `NaN` para posterior reconstrução.
   - Offset noturno do piranômetro:** Leituras residuais de irradiância entre `20h00` e `04h55` foram zeradas (`0,0 W/m²`) por ausência física de radiação solar.
   - Sensores travados:** Sequências com 6 ou mais leituras diurnas consecutivas idênticas ($\ge 30$ minutos congelados) na estação meteorológica foram marcadas como `NaN` para reestimativa.

4. Estratégia de Imputação (Preenchimento de Lacunas):
   - Estação Meteorológica:** Aplicada interpolação linear (`limit=3`, até 15 minutos) para preservar a curva suave da radiação e temperatura ao longo do dia — evitando o uso de média ou mediana, que criariam quedas artificiais durante o horário de sol devido ao peso das leituras noturnas.
   - Inversores (Reconstrução Física):** As lacunas de `TOTALACTIVEPOWER` (incluindo os erros de `2.147.483.647 W` removidos) foram reconstruídas pela variação do contador acumulado de energia diária (`TODAYYIELD`):
     $$\text{Potência Reconstruída (W)} = \Delta \text{TODAYYIELD (Wh)} \times 12$$
     *(onde o fator $12$ converte o intervalo de 5 minutos em $\frac{1}{12}$ de hora, limitado entre `0` e `125.000 W`)*. Para falhas na primeira leitura do dia, adotou-se `TOTALDCPOWER × 0,98`.
   - Demais grandezas elétricas e térmicas:** Interpoladas linearmente agrupadas por inversor e dia (`['PSKEY', 'DIA']`), impedindo contaminação entre dias ou equipamentos distintos.

5. Preservação de Outliers Operacionais Reais:**
   * **Clipping (`125.000 W`):** Mantido por representar o teto nominal real dos inversores.
   * **Curtailment (`~60.000 W` nos dias 11/10 e 25/10):** Mantido por refletir restrição real de injeção na rede.
   * **Geração zerada (`0 W`) em horário diurno:** Mantida por representar paradas reais por superaquecimento ou falha de isolamento — eventos-alvo para os modelos de diagnóstico e classificação.

## 2.2 Validação Pós-Limpeza (Antes vs. Depois)

| Indicador de Qualidade | Resultado Pós-Limpeza |
| :--- | :---: |
| Duplicatas removidas (Estação / Inversores) | 89 / 1.086 |
| Nulos restantes na Estação Meteorológica | **0** |
| Nulos restantes nas variáveis principais dos Inversores | **0** |
| Exemplo de reconstrução (`2093517_1_8_1` em `31/10/2026 07:10`) | `2.147.483.647,00 W` $\rightarrow$ **`18.000,00 W`** |


============================================================================================
# Integração e Feature Engineering - fase3 (fase/eng)
============================================================================================

## 3.1 Resumo das Decisões e Ações Executadas

# 1- Junção Temporal entre Inversores e Estação Meteorológica:

- Foi realizado um inner join pela chave exata DEVICETIME, pois o cálculo de eficiência e Performance Ratio exige medições simultâneas de potência elétrica do inversor e irradiância solar no mesmo instante.

- Das 90.540 leituras dos inversores, 90.300 encontraram correspondência exata na estação meteorológica; as 240 leituras restantes (de 11 inversores em ~22 timestamps) ficaram sem par devido a breves falhas de comunicação/registro do datalogger da estação e foram descartadas para evitar imputação artificial de radiação.

# 2- Construção das Colunas Obrigatórias (Seção 4.4) e Proteção Numérica:

- Antes do cálculo de razões, valores ausentes foram tratados e denominadores protegidos contra divisão por zero, garantindo ausência absoluta de NaN e Inf na janela operacional:

 - `hora_decimal` (h): Representação contínua do horário ($\text{hora} + \frac{\text{minuto}}{60}$) extraída de DEVICETIME para capturar o perfil diário de geração.

- `potencia_instalada_kwp` (kWp): Estimada individualmente por inversor (PSKEY) pela mediana de DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION apenas nas leituras com SLOPEDAILYIRRADIATION > 500 Wh/m² (evitando distorções de baixa radiação no início do dia), com fallback pela mediana geral da usina caso algum equipamento não atinja o limiar.

- `potencia_ativa_kw` (kW): Conversão direta de TOTALACTIVEPOWER de Watts para quilowatts (TOTALACTIVEPOWER / 1000), com nulos e eventuais ruídos negativos noturnos zerados via .clip(lower=0)

- `pr_intervalo` (0 a 1,2): Razão entre potência ativa e potência teórica (potencia_ativa_kw / (potencia_instalada_kwp * SLOPETRANSIENTIRRADIATION / 1000)), calculada exclusivamente quando SLOPETRANSIENTIRRADIATION >= 200 W/m² para eliminar instabilidade numérica do amanhecer/entardecer e período noturno.

# 3- Atributos Estruturais e Físicos Auxiliares:

- `Identificação física`: Decomposição da chave PSKEY para extrair CAIXA, ENDERECO e criar o identificador legível INV_ID, além da extração da data calendário (DATA).

- `Indicadores térmicos e de conversão`: Criação de DELTA_TEMP_MODULO (TEMPPVMODULE - AMBIENTTEMPERATURE) para monitorar perda térmica das células e EFICIENCIA_INV (potencia_ativa_kw / p_dc_kw, limitada entre 0 e 1 para potência CC > 0,1 kW) para avaliar o rendimento da etapa de inversão.

# 4- Definição da Variável Alvo (baixa_performance) e Diagnóstico de Desbalanceamento:

- Dentro do recorte operacional válido (df_valido, com SLOPETRANSIENTIRRADIATION >= 200 W/m²), a variável alvo binária foi definida como 1 quando pr_intervalo < 0.70 e 0 caso contrário (leituras noturnas no df_merged completo receberam 0).

- Foi gerado o gráfico de barras fase3_alvo_desbalanceamento.png evidenciando a proporção entre operação normal e anomalias, o que fundamenta tecnicamente o uso de SMOTE e métricas sensíveis à classe minoritária na etapa de modelagem.

# 5- Validação Cruzada contra o SCADA (Energia e PR Diário):

# A energia diária oficial registrada pelo SCADA (df_diario) foi confrontada com dois métodos independentes reconstruídos a partir da base de 5 minutos:

-Método (a) — Contador acumulado: Soma diária do valor máximo de TODAYYIELD por inversor (Wh para kWh).

-Método (b) — Integração de potência: Soma diária de potencia_ativa_kw * (5 / 60).

# Também foi calculado o Performance Ratio diário da usina inteira (PR_CALCULADO, usando ENERGIA_B_POTENCIA_KWH / (potencia_total_usina_kwp * HSP_POA_KWH_M2)) para auditar a aderência frente ao indicador oficial PLANTPR.

## 3.2 Validação Pós-Integração e Consistência SCADA
- Indicador de Qualidade e Consistência:	Resultado Pós-Integração
- Leituras sincronizadas (inner join em DEVICETIME):	90.300 (de 90.540 dos inversores)
- Leituras órfãs descartadas (falha de datalogger da estação):	240 (~22 timestamps)
- Nulos ou infinitos (NaN / Inf) na janela válida (df_valido): 	0 (validado via assert)
- Artefato visual de desbalanceamento gerado:	fase3_alvo_desbalanceamento.png
- Auditoria diária contra o SCADA (df_val_scada):	Energia (Métodos A e B) e PR_CALCULADO
   vs. PLANTPR

============================================================================================
# Correlação Clima x Geração e Análise de Performance - fase4 (fase/analise-diagnose)
============================================================================================

Com a base integrada e validada da Fase 3 (`df_integrado`, `df_sol` e `df_diario`), foi executada a análise de correlação entre clima e geração, o diagnóstico visual dos regimes operacionais e o ranqueamento de desempenho dos 20 inversores ao longo de outubro de 2026.

## Conclusões da Fase 4

1. **Principais Direcionadores da Geração e Multicolinearidade:**
   - A irradiância no plano inclinado (`SLOPETRANSIENTIRRADIATION`, `r = +0,91`) e a corrente CC (`MPPT1CURRENT`, `r = +1,00`) são as variáveis mais fortemente associadas à potência ativa gerada.
   - As medições de irradiância inclinada e horizontal apresentam correlação perfeita (`r = +1,00`), indicando redundância informacional (multicolinearidade) a ser considerada na seleção de atributos dos modelos preditivos.

2. **Separação Clara dos Regimes Operacionais da Usina:**
   - O gráfico de dispersão POA × Potência confirmou quatro comportamentos distintos: operação linear proporcional ao sol, limitação nominal (*clipping*) em **125 kW**, cortes externos (*curtailment*) em patamar de **~60 kW** e paradas forçadas (**0 kW**) mesmo sob alta irradiância.

3. **Distinção entre Perdas Sistêmicas e Falhas Pontuais:**
   - O gráfico diário e o mapa de calor `20 × 31` comprovaram que quedas globais de PR em datas específicas (como os dias de *curtailment*) afetam todos os inversores simultaneamente (colunas inteiras amareladas), enquanto quedas severas em células ou linhas isoladas apontam equipamentos específicos com degradação ou indisponibilidade que lideram o topo do ranking de baixa performance.

4. **Correlação vs. Causalidade na Telemetria Fotovoltaica:**
   - **`TEMPPVMODULE` × `potencia_ativa_kw` (`r = +0,79`) — Variável Confundidora:** O aquecimento dos módulos não provoca aumento de potência; ambos sobem juntos por serem causados simultaneamente pela **irradiância solar** (`SLOPETRANSIENTIRRADIATION`, com `r = 0,88` com a temperatura do módulo e `r = 0,91` com a potência). Ao descontar o efeito da irradiância via `pr_intervalo`, a correlação térmica torna-se negativa (`TEMPPVMODULE × pr_intervalo = -0,27`), comprovando a perda física de eficiência pelo calor.
   - **`INTERNALAIRTEMPERATURE` × `potencia_ativa_kw` (`r = +0,70`) — Causalidade Reversa:** É o processamento de alta potência elétrica (somado à temperatura ambiente, `r = 0,82`) que aquece o interior do inversor, e não o inverso.
   - **`MPPT1CURRENT` × `TOTALDCPOWER` × `potencia_ativa_kw` (`r = +1,00`) — Identidade Física:** Decorre diretamente da equação eletrotécnica de potência (`P = V × I` sob tensão MPPT estabilizada), e não de causalidade estatística independente.
   - **`hora_decimal` × `AMBIENTTEMPERATURE` (`r = +0,49`) — Marcador Cronológico:** O horário apenas acompanha o ciclo diário de aquecimento térmico acumulado, sem exercer efeito físico direto sobre o ar.


================================================================================
# Regressão: Modelo de Geração Esperada - fase5 (fase/regressao)
================================================================================

## Conclusões da Fase 5

1. **Capacidade Preditiva e Controle de Superajuste (*Overfitting*):**
   - A geração elétrica em regime saudável é explicada com altíssima precisão pelas variáveis meteorológicas e pela potência nominal instalada (`R² = 1,00` arredondado em teste).
   - A comparação entre treino e teste comprovou que árvores muito rasas sofrem *underfitting* (`max_depth=4`, `rmse_teste = 5,05 kW`), enquanto profundidades maiores (`16` e `None`) reduzem apenas o erro de treino sem melhorar o teste. O **`DecisionTreeRegressor(max_depth=12)`** atingiu o menor erro de generalização (`mae_teste = 0,88 kW` e `rmse_teste = 1,59 kW`), superando também o melhor KNN (`K=3`, `rmse_teste = 2,00 kW`).

2. **Concentração das Perdas e Perfis Distintos de Falha:**
   - Em outubro de 2026, a usina deixou de gerar **13.202,58 kWh**, representando uma perda financeira total de **R$ 6.601,29**.
   - Quase metade de todo o prejuízo (**48,2%**, ou **R$ 3.184,35**) concentra-se em apenas três inversores com comportamentos distintos: **`2093517_1_9_3`** (maior perda financeira com **2.974,41 kWh / R$ 1.487,20** em apenas 358 intervalos, indicando desligamentos ou falhas severas sob sol forte), **`2093517_1_4_2`** (**2.413,11 kWh / R$ 1.206,56** diluídos em 1.849 intervalos, indicando degradação crônica contínua) e **`2093517_1_7_3`** (**981,18 kWh / R$ 490,59** em 637 intervalos).

3. **Insumo Direto para a Matriz de Custos da Fase 7:**
   - Cada intervalo anômalo representa uma perda média de **2,978 kWh**, estabelecendo um custo médio empírico de **R$ 1,49 por Falso Negativo (`custo_medio_fn`)** para fundamentar a avaliação econômica dos classificadores.


================================================================================
# Classificação: Detector de Baixa Performance - fase6 (fase/classificacao)
================================================================================

 ## Conclusões da Fase 6

1. **Superação do Baseline e Armadilha da Acurácia:**
   - O `DummyClassifier` atinge **92% de acurácia** (`0,92`) apenas prevendo `Normal (0)` em todos os intervalos, mas registra **`recall_1 = 0,00`** e **`f1_teste = 0,00`**, deixando passar todas as **887 falhas reais (`FN = 887`)**. Ambos os modelos treinados superam amplamente essa régua na detecção da classe minoritária.

2. **Efeito do Balanceamento, Overfitting e Trade-off Precisão × Recall:**
   - Com o treino balanceado em 50/50, tanto o KNN quanto a Árvore passam a priorizar a detecção da classe rara, elevando o gap de superajuste em configurações sem restrição (`max_depth=None` e `n_neighbors=1` atingem `f1_treino = 1,00` contra `0,68` e `0,62` no teste).
   - No confronto entre os finalistas, observa-se um trade-off claro: o **`KNN (K=5, Padronizado)`** entrega maior equilíbrio global (**`F1 = 0,54`**, **`Precisão = 0,48`**, `FP = 597`, `FN = 335`), enquanto a **`Árvore (max_depth=8)`** maximiza a sensibilidade (**`Recall = 0,80`**, capturando **713 de 887 falhas** e reduzindo `FN` para **174**, ao custo de `FP = 1.656` e `Precisão = 0,30`).

3. **Fatores Físicos Determinantes e Interpretabilidade Operacional:**
   - A análise de `feature_importances_` e `export_text` demonstra que **86%** do poder de decisão da árvore concentra-se em três variáveis físicas: **`MPPT1VOLTAGE` (57%)**, **`potencia_instalada_kwp` (18%)** e **`INTERNALAIRTEMPERATURE` (11%)**, permitindo diagnosticar quedas de tensão nos arranjos CC, aquecimento interno dos inversores e diferenças de porte dos equipamentos por meio de regras legíveis. 


================================================================================
# Avaliação de Negócio e Veredito Final - fase7 (fase/avaliacao-negocio)
================================================================================

   ## Conclusões da Fase 7 e Veredito de Implantação

1. **Economia Comprovada frente ao Baseline:**
   - Operar sem detector (`Baseline`, que nunca emite alerta) gera um prejuízo oculto de **R$ 1.320,56** apenas nos intervalos do conjunto de teste devido às **887 falhas não detectadas (`FN`)**.
   - O **`KNN (K=5, Padronizado)`** reduz esse custo operacional para **R$ 797,24** no cenário base (`FP = R$ 0,50`), proporcionando uma economia líquida de **R$ 523,31 (-39,6%)** no conjunto de teste.

2. **Dominância Financeira do KNN na Análise de Sensibilidade:**
   - Embora a **`Árvore (max_depth=8)`** alcance maior sensibilidade (`Recall = 0,80`, reduzindo `FN` para **174** e o custo de energia perdida para **R$ 259,05**), o excesso de **1.656 alarmes falsos (`FP`)** eleva o custo de triagem para **R$ 828,00** no cenário base (custo total de **R$ 1.087,05**, economia de **R$ 233,51**).
   - Na análise de sensibilidade, o **`KNN (K=5, Padronizado)`** vence em **todos os cenários avaliados**: **R$ 647,99** (contra R$ 673,05 da Árvore com `FP = R$ 0,25`), **R$ 797,24** (contra R$ 1.087,05 com `FP = R$ 0,50`) e **R$ 1.095,74** (contra R$ 1.915,05 com `FP = R$ 1,00`, cenário em que a Árvore passa a custar mais caro que o próprio Baseline devido à fadiga de alarmes).

3. **Veredito Final de Produção (Arquitetura Híbrida Orientada ao Propósito):**
   - **Detector de Alertas em Operação:** Implantação do **`KNN (K=5, Padronizado)`** (`F1 = 0,54`) como motor principal de disparo de alertas no centro de monitoramento, por minimizar o custo operacional total em qualquer cenário de triagem e evitar sobrecarga da equipe com alarmes falsos.
   - **Diagnóstico Explicável e Quantificação Financeira:** Uso complementar da **`Árvore de Decisão (max_depth=8)`** para fornecer regras físicas legíveis aos técnicos de campo (`MPPT1VOLTAGE`, `potencia_instalada_kwp`, `INTERNALAIRTEMPERATURE`) e do **`DecisionTreeRegressor(max_depth=12)`** (`MAE = 0,88 kW`, `RMSE = 1,59 kW`) para contabilizar continuamente as perdas em `kWh` e `R$`, priorizando a manutenção preventiva nos inversores críticos (`2093517_1_9_3`, `2093517_1_4_2` e `2093517_1_7_3`).