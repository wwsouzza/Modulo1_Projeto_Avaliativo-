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
# Tratamento e Limpeza de Dados na fase/data-prep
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



