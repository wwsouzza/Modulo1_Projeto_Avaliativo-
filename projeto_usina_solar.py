import warnings
warnings.filterwarnings('ignore')

# Importação das bibliotecas a serem usadas ao longo do projeto
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
classification_report, confusion_matrix, f1_score, precision_score, recall_score)
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import make_pipeline
from sklearn.utils import resample
from sklearn.dummy import DummyClassifier
from sklearn.tree import export_text
from sklearn.metrics import ConfusionMatrixDisplay

# Configuração de parâmetros para visualização completo do describe
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:,.2f}'.format)

# Configuração de parâmetros para visualização
plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid')

# Definição de constantes (Constante par qualquer sorteio aleatório de dados, garantindo reprodutibilidade)
RANDOM_STATE = 42

#=============================================================================
# FASE 1: CARGA E ANÁLISE EXPLORATÓRIA (EDA)
#=============================================================================

# 1.1 Carga Inicial SEM Tratamento (Para diagnosticar falhas estruturais dos CSVs)
#    Os arquivos brutos foram inspecionados sem tratamento para comprovar três problemas 
#    estruturais:
#    (a) rodapé textual ("8969 row(s) affected") no CSV da estação meteorológica;
#    (b) strings com espaço em branco (' ') mascarando valores ausentes;
#    (c) exportação em ordem cronológica decrescente (31/10 -> 01/10).

df_diario_teste = pd.read_csv('usina_diario_out2026.csv')
df_meteo_teste = pd.read_csv('estacao_meteorologica_5min_out2026.csv')
df_inv_teste = pd.read_csv('inversores_5min_out2026.csv')

print("== DIAGNÓSTICO 1: RODAPÉ TEXTUAL NA ESTAÇÃO METEOROLÓGICA ==")
print("Últimas 2 linhas de estacao_meteorologica_5min_out2026.csv sem skipfooter:")
print(df_meteo_teste[['PSKEY', 'DEVICETIME', 'SLOPETRANSIENTIRRADIATION']].tail(2))

print("\n=== DIAGNÓSTICO 2: ESPAÇOS EM BRANCO (' ') LIDOS COMO TEXTO ===")
# Conta quantos espaços em branco (' ') existem em cada tabela sem ser reconhecidos como nulos (NaN)
espacos_meteo = (df_meteo_teste == ' ').sum().sum()
espacos_inv = (df_inv_teste == ' ').sum().sum()

print(f"Total de células com espaço em branco (' ') não detectadas como NaN:")
print(f"  - Estação Meteorológica: {espacos_meteo} células (ex.: UUID = {repr(df_meteo_teste['UUID'].iloc[0])})")
print(f"  - Inversores: {espacos_inv} células (ex.: UUID = {repr(df_inv_teste['UUID'].iloc[0])})")

print("\n=== DIAGNÓSTICO 3: ORDENAÇÃO DECRESCENTE DAS DATAS ===")
print(f"Usina Diário -> Primeira linha: {df_diario_teste['DATA'].iloc[0]} | Última linha: {df_diario_teste['DATA'].iloc[-1]}")
print(f"Inversores   -> Primeira linha: {df_inv_teste['DEVICETIME'].iloc[0]} | Última linha: {df_inv_teste['DEVICETIME'].iloc[-1]}")


# 1.2 Carga Corrigida (Aplicando na_values e skipfooter)
#    - Aplicou-se na_values=[' ', ''] para converter células vazias em NaN nativo.
#    - Aplicou-se skipfooter=1 com engine='python' na estação para ignorar o log final.
#    - As tabelas carregadas foram nomeadas com sufixo '_raw' para manter os dados
#      originais intactos para auditoria "antes vs. depois" na Fase 2.
na_tokens = [' ', '']

df_diario_raw = pd.read_csv('usina_diario_out2026.csv', na_values=na_tokens)
df_meteo_raw = pd.read_csv('estacao_meteorologica_5min_out2026.csv', na_values=na_tokens,
    skipfooter=1, engine='python')
df_inv_raw = pd.read_csv('inversores_5min_out2026.csv', na_values=na_tokens)
print("\n=== CONFIRMAÇÃO APÓS CARGA CORRIGIDA ===")
print("\n=== CONFIRMAÇÃO APÓS CARGA CORRIGIDA ===")
print("Última linha de df_meteo_raw agora (sem o rodapé):", df_meteo_raw[['PSKEY', 'DEVICETIME', 'SLOPETRANSIENTIRRADIATION']].tail(1).to_dict('records'))
print("Células com espaço em branco (' ') restantes em Inversores:", (df_inv_raw == ' ').sum().sum())


# 1.3 Análise Descritiva e Evidências de Códigos de Erro nos Dados Originais
#    O .describe() e filtros de domínio físico identificaram estouros de registrador 
#    (2.147.483.647 W e 3.276,7 °C) e picos espúrios de irradiância (> 1.500 W/m²), 
#    que distorcem médias e desvios padrão e orientam as regras de limpeza da Fase 2.
tabelas_raw = {
    'Usina Diário': df_diario_raw,
    'Estação Meteorológica (5 min)': df_meteo_raw,
    'Inversores (5 min)': df_inv_raw
}

for nome, df in tabelas_raw.items():
    print(f"\n{'='*70}\nTABELA: {nome} | Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas\n{'='*70}")
    info_nulos = pd.DataFrame({
        'Tipo': df.dtypes,
        'Nulos': df.isna().sum(),
        'Nulos (%)': (df.isna().mean() * 100).round(2)
    })
    print("Colunas com valores nulos:")
    print(info_nulos[info_nulos['Nulos'] > 0])
    print("\nResumo Estatístico (.describe()):")
    print(df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(2))

print("\n=== EXEMPLOS DE CÓDIGOS DE ERRO ENCONTRADOS NOS DADOS CRUS ===")
erros_potencia = df_inv_raw[df_inv_raw['TOTALACTIVEPOWER'] > 150000][['PSKEY', 'DEVICETIME', 'TOTALACTIVEPOWER']]
print(f"Leituras com código de erro na potência (2147483647): {len(erros_potencia)} ocorrências")
print(erros_potencia.head(3).to_string(index=False))

erros_temp = df_meteo_raw[df_meteo_raw['AMBIENTTEMPERATURE'] > 70][['DEVICETIME', 'AMBIENTTEMPERATURE', 'TEMPPVMODULE']]
print(f"\nLeituras com código de erro na temperatura ambiente (3276.7): {len(erros_temp)} ocorrências")
print(erros_temp.head(3).to_string(index=False)) 

erros_temp_inv = df_inv_raw[df_inv_raw['INTERNALAIRTEMPERATURE'] > 150][['PSKEY', 'DEVICETIME', 'INTERNALAIRTEMPERATURE']]
print(f"\nLeituras com código de erro na temperatura interna (3276.7): {len(erros_temp_inv)} ocorrências")
print(erros_temp_inv.head(3).to_string(index=False))

picos_irrad = df_meteo_raw[df_meteo_raw['SLOPETRANSIENTIRRADIATION'] > 1500][
    ['DEVICETIME', 'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION']
]
print(f"\nLeituras com picos espúrios de irradiância (> 1500 W/m²): {len(picos_irrad)} ocorrências (máx.: {picos_irrad['SLOPETRANSIENTIRRADIATION'].max():.2f} W/m²)")
print(picos_irrad.head(3).to_string(index=False))

# 1.4 Visualizações Exploratórias (4 gráficos)
#      Nos boxplots de potência (< 200.000 W) e temperatura (< 150 °C), aplicaram-se
#      filtros apenas em cópias temporárias de plotagem para impedir que os códigos
#      de erro de registrador achatassem a escala visual dos equipamentos normais.

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Gráfico 1: Histograma da irradiância no plano (POA)
sns.histplot(df_meteo_raw['SLOPETRANSIENTIRRADIATION'].dropna(), bins=50, ax=axes[0, 0], color='goldenrod')
axes[0, 0].set_title('Distribuição da Irradiância no Plano (POA) - Dados Crus')
axes[0, 0].set_xlabel('Irradiância POA (W/m²)')

# Gráfico 2: Série diária de energia da usina
df_d_plot = df_diario_raw.copy()
df_d_plot['DATA_DT'] = pd.to_datetime(df_d_plot['DATA'], format='%d/%m/%Y')
df_d_plot = df_d_plot.sort_values('DATA_DT')
axes[0, 1].plot(df_d_plot['DATA_DT'], df_d_plot['DAILYYIELDOFPLANT'] / 1e6, marker='o', color='seagreen')
axes[0, 1].set_title('Energia Diária Gerada pela Usina (MWh) - Outubro/2026')
axes[0, 1].set_ylabel('Energia (MWh)')
axes[0, 1].tick_params(axis='x', rotation=45)

# Gráfico 3: Curva de irradiância em dia de sol (06/10) vs dia nublado (04/10)
m_tmp = df_meteo_raw.copy()
m_tmp['dt'] = pd.to_datetime(m_tmp['DEVICETIME'])
for dia_ref, cor, lbl in [(6, 'darkorange', 'Dia de Sol (06/10)'), (4, 'steelblue', 'Dia Nublado (04/10)')]:
    sub = m_tmp[m_tmp['dt'].dt.day == dia_ref].sort_values('dt')
    hora = sub['dt'].dt.hour + sub['dt'].dt.minute / 60.0
    axes[1, 0].plot(hora, sub['SLOPETRANSIENTIRRADIATION'], label=lbl, color=cor)
axes[1, 0].set_title('Perfil Diário de Irradiância POA: Dia Limpo vs. Dia Nublado')
axes[1, 0].set_xlabel('Hora do Dia')
axes[1, 0].set_ylabel('Irradiância POA (W/m²)')
axes[1, 0].legend()

# Gráfico 4: Boxplot da potência ativa por inversor (filtrando código de erro 2147483647 para visualização)
inv_vis = df_inv_raw[df_inv_raw['TOTALACTIVEPOWER'] < 200000].copy()
inv_vis['INV_CURTO'] = inv_vis['PSKEY'].str.replace('2093517_1_', '', regex=False)
sns.boxplot(data=inv_vis, x='INV_CURTO', y='TOTALACTIVEPOWER', ax=axes[1, 1], palette='viridis')
axes[1, 1].set_title('Distribuição da Potência Ativa (W) por Inversor')
axes[1, 1].set_xlabel('Inversor (Caixa_Endereço)')
axes[1, 1].set_ylabel('Potência Ativa (W)')
axes[1, 1].tick_params(axis='x', rotation=45)



plt.tight_layout()
plt.savefig('eda_fase1.png', dpi=150, bbox_inches='tight')
#plt.show()

# 1.5 Visualizações Exploratórias Complementares (Diagnóstico de Operação)
#      No histograma de resistência de isolamento, adotou-se escala logarítmica no
#      eixo Y (yscale='log') para tornar visíveis as ocorrências raras abaixo do
#      limite de segurança (20 kΩ) frente ao volume total de 91.626 registros.
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Gráfico 5: Temperatura Interna por Inversor (filtrando código de erro 3276.7)
inv_temp = df_inv_raw[df_inv_raw['INTERNALAIRTEMPERATURE'] < 150].copy()
inv_temp['INV_CURTO'] = inv_temp['PSKEY'].str.replace('2093517_1_', '', regex=False)
sns.boxplot(data=inv_temp, x='INV_CURTO', y='INTERNALAIRTEMPERATURE', ax=axes[0], palette='coolwarm')
axes[0].axhline(75, color='red', linestyle='--', linewidth=1.2, label='Zona crítica (> 75 °C)')
axes[0].set_title('Temperatura Interna (°C) por Inversor')
axes[0].set_xlabel('Inversor (Caixa_Endereço)')
axes[0].set_ylabel('Temperatura Interna (°C)')
axes[0].tick_params(axis='x', rotation=45)
axes[0].legend()

# Gráfico 6: Evolução Diária do PLANTPR (Resumo SCADA)
df_d_pr = df_diario_raw.copy()
df_d_pr['DATA_DT'] = pd.to_datetime(df_d_pr['DATA'], format='%d/%m/%Y')
df_d_pr = df_d_pr.sort_values('DATA_DT')
axes[1].plot(df_d_pr['DATA_DT'], df_d_pr['PLANTPR'], marker='o', color='navy', label='PLANTPR (SCADA)')
axes[1].axhline(0.75, color='red', linestyle='--', linewidth=1.2, label='Referência 0,75')
axes[1].set_title('Performance Ratio Diário (PLANTPR)')
axes[1].set_xlabel('Data (Outubro 2026)')
axes[1].set_ylabel('Performance Ratio (0 a 1)')
axes[1].set_ylim(0.55, 0.90)
axes[1].tick_params(axis='x', rotation=45)
axes[1].legend()

# Gráfico 7: Resistência de Isolamento do Arranjo (kΩ) - Escala Logarítmica
sns.histplot(df_inv_raw['ARRAYINSULATIONRESISTANCE'].dropna(), bins=40, ax=axes[2], color='teal')
axes[2].set_yscale('log')
axes[2].axvline(20, color='red', linestyle='--', linewidth=1.5, label='Limite de Segurança (20 kΩ)')
axes[2].set_title('Resistência de Isolamento (kΩ) - Escala Log')
axes[2].set_xlabel('Resistência de Isolamento (kΩ)')
axes[2].set_ylabel('Frequência (escala log)')
axes[2].legend()

plt.tight_layout()
plt.savefig('eda_fase1_complementar.png', dpi=150, bbox_inches='tight')
#plt.show()

# ==============================================================================
# FASE 2: TRATAMENTO E LIMPEZA DE DADOS (DATA PREP)
# ==============================================================================

# Cópia dos DataFrames Originais para Tratamento
df_diario = df_diario_raw.copy()
df_meteo = df_meteo_raw.copy()
df_inv = df_inv_raw.copy()


# 2.1 Remoção de colunas sem dados, constantes ou sem documentação
#    Foram descartadas colunas 100% nulas, colunas
#    constantes (PSID/PSKEY únicos) e colunas zeradas de medidores de fronteira não
#    instalados. A coluna 'PRADIATIONH' foi removida por não possuir definição no
#    dicionário oficial do SCADA (redundância inversa do PR), evitando ruído.

cols_remover_diario = [
    'PSID', 'PSKEY', 'PLANTPOWER', 'INSTALLEDPOWEROFPLANT', 'PRADIATIONH',
    'INVERTERACPOWERNORMALIZATION', 'INVERTERACPOWER', 'GRIDINJECTIONPOWER',
    'SELFCONSUMPTIONPOWER', 'TOTALGRIDINJECTION', 'TOTALSELFCONSUMPTION',
    'DAILYGRIDINJECTION', 'DAILYSELFCONSUMPTION', 'DAILYLOADCONSUMPTION', 'TOTALLOADCONSUMPTION'
]
cols_remover_meteo = [
    'PSID', 'PSKEY', 'UUID', 'DEVICENAME', 'DEVFAULTSTATUS',
    'COMMUNICATIONDEVSN', 'TOTALHORIZONTALIRRADIATION', 'TOTALSLOPEIRRADIATION'
]
cols_remover_inv = [
    'PSID', 'UUID', 'DEVICENAME', 'DEVFAULTSTATUS', 'DEVSTATUS', 'COMMUNICATIONDEVSN'
]

df_diario.drop(columns=cols_remover_diario, inplace=True, errors='ignore')
df_meteo.drop(columns=cols_remover_meteo, inplace=True, errors='ignore')
df_inv.drop(columns=cols_remover_inv, inplace=True, errors='ignore')


# 2.2 Padronização de datas e ordenação ascendente
#    Transformação das colunas datas de data e hora em objetos de tempos reais
#    O banco SCADA exportou os registros em ordem decrescente; a ordenação 
#    ascendente é obrigatória para calcular diferenças temporais e interpolações. 

df_diario['DATA'] = pd.to_datetime(df_diario['DATA'], format='%d/%m/%Y')
df_diario = df_diario.sort_values('DATA').reset_index(drop=True)

df_meteo['DEVICETIME'] = pd.to_datetime(df_meteo['DEVICETIME'])
df_meteo = df_meteo.sort_values('DEVICETIME').reset_index(drop=True)

df_inv['DEVICETIME'] = pd.to_datetime(df_inv['DEVICETIME'])
df_inv = df_inv.sort_values(['PSKEY', 'DEVICETIME']).reset_index(drop=True)


# 2.3 Eliminação de duplicatas temporais
#    Duplicatas exatas (89 na estação e 1.086 nos inversores)
#    foram removidas mantendo a primeira ocorrência por timestamp.

dup_meteo = df_meteo.duplicated(subset=['DEVICETIME']).sum()
dup_inv = df_inv.duplicated(subset=['PSKEY', 'DEVICETIME']).sum()

df_meteo = df_meteo.drop_duplicates(subset=['DEVICETIME']).reset_index(drop=True)
df_inv = df_inv.drop_duplicates(subset=['PSKEY', 'DEVICETIME']).reset_index(drop=True)

assert df_meteo.duplicated(subset=['DEVICETIME']).sum() == 0
assert df_inv.duplicated(subset=['PSKEY', 'DEVICETIME']).sum() == 0
print(f"Duplicatas removidas -> Estação: {dup_meteo} | Inversores: {dup_inv}")


# 2.4 Tratamento de códigos de erro de hardware, impossibilidades físicas e travamentos

# 1) Estouro de registrador e picos espúrios
#    Valores de 2.147.483.647 W  e 3.276,7 °C , além de picos espúrios de 
#    irradiância (> 1.500 W/m², acima da constante solar)
#    Foram convertidos em NaN para reconstrução posterior. A decisão de negócio   
df_inv.loc[df_inv['TOTALACTIVEPOWER'] > 150000, 'TOTALACTIVEPOWER'] = np.nan
df_inv.loc[df_inv['INTERNALAIRTEMPERATURE'] > 150, 'INTERNALAIRTEMPERATURE'] = np.nan
df_meteo.loc[df_meteo['AMBIENTTEMPERATURE'] > 70, 'AMBIENTTEMPERATURE'] = np.nan
df_meteo.loc[df_meteo['SLOPETRANSIENTIRRADIATION'] > 1500, 'SLOPETRANSIENTIRRADIATION'] = np.nan

# 2) Ruído (offset) do piranômetro durante a noite (20h às 04h55 -> 0.0 W/m²)
#    Leituras de irradiância entre 20h e 04h55 foram zeradas (0.0 W/m²) para eliminar
#    o offset elétrico noturno do piranômetro.
horas_meteo = df_meteo['DEVICETIME'].dt.hour
mask_noite = (horas_meteo >= 20) | (horas_meteo < 5)
df_meteo.loc[mask_noite, ['SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION']] = 0.0

# 3) Detecção de sensores travados na estação meteorológica (>= 6 leituras seguidas idênticas = 30 min)
#    Sensores travados por >= 30 min (6 leituras idênticas), foram convertidos em NaN 
#    para reconstrução.
cols_sensor_meteo = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION',
    'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED'
]
for col in cols_sensor_meteo:
    # Não considera zero noturno de irradiância como travamento
    blocos = (df_meteo[col] != df_meteo[col].shift()).cumsum()
    tamanho_bloco = df_meteo.groupby(blocos)[col].transform('count')
    travado = (tamanho_bloco >= 6) & (df_meteo[col] > 0)
    df_meteo.loc[travado, col] = np.nan


# 2.5 Preenchimento (imputação) de valores ausentes

# A) Estação Meteorológica: interpolação linear para falhas curtas (até 3 intervalos = 15 min)
#    - Estação Meteorológica: Usou-se interpolação linear com limit=3 (até 15 min) em vez
#      de média/mediana, pois a mediana mensal da irradiância (10,88 W/m²) é puxada pela
#      noite e criaria quedas artificiais durante o dia.
cols_interp_meteo = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION',
    'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED'
]
df_meteo[cols_interp_meteo] = df_meteo[cols_interp_meteo].interpolate(method='linear', limit=3)

# Fallbacks físicos para lacunas maiores na estação
df_meteo['TEMPPVMODULE'] = df_meteo['TEMPPVMODULE'].fillna(df_meteo['AMBIENTTEMPERATURE'])
df_meteo['WINDSPEED'] = df_meteo['WINDSPEED'].fillna(df_meteo['WINDSPEED'].median())
df_meteo[cols_interp_meteo] = df_meteo[cols_interp_meteo].bfill().ffill()

# B) Inversores: reconstrução da potência ativa via variação do contador TODAYYIELD (5 min = 1/12 h)
#    - A potência ativa ausente/corrompida foi reconstruída fisicamente pela
#      variação do contador acumulado TODAYYIELD (delta_Wh * 12, pois 5 min = 1/12 h),
#      com fallback em TOTALDCPOWER * 0.98 (eficiência típica) na primeira leitura do dia.
df_inv['DIA'] = df_inv['DEVICETIME'].dt.date
delta_wh = df_inv.groupby(['PSKEY', 'DIA'])['TODAYYIELD'].diff()
potencia_reconstruida = (delta_wh * 12).clip(lower=0, upper=125000)

df_inv['TOTALACTIVEPOWER'] = df_inv['TOTALACTIVEPOWER'].fillna(potencia_reconstruida)
df_inv['TOTALACTIVEPOWER'] = df_inv['TOTALACTIVEPOWER'].fillna(df_inv['TOTALDCPOWER'] * 0.98)

# C) Demais variáveis contínuas dos inversores: interpolação dentro do mesmo inversor e dia
#    - Demais variáveis contínuas foram interpoladas dentro do mesmo inversor e dia
#    (groupby ['PSKEY', 'DIA']) para nunca misturar dias ou equipamentos distintos.
#    Preservação de outliers físicos reais (Decisão de Negócio):
#    - Potência travada em 125.000 W foi MANTIDA (clipping nominal real dos inversores).
#    - Potência limitada a ~60.000 W nos dias 11/10 e 25/10 foi MANTIDA (curtailment).
#    - Potência igual a 0 W em horário diurno foi MANTIDA, pois representa paradas reais
#      por falha (superaquecimento/isolamento) que os modelos de ML devem detectar.
cols_interp_inv = ['INTERNALAIRTEMPERATURE', 'MPPT1VOLTAGE', 'MPPT1CURRENT', 'ARRAYINSULATIONRESISTANCE']
for col in cols_interp_inv:
    df_inv[col] = df_inv.groupby(['PSKEY', 'DIA'])[col].transform(
        lambda s: s.interpolate(method='linear', limit=3).bfill().ffill()
    )

df_inv.drop(columns=['DIA'], inplace=True)    


# 2.6 Verificação final da Fase 2 (Antes vs. Depois)


print("\n=== RESUMO PÓS-LIMPEZA (FASE 2) ===")
print(f"Nulos restantes na Estação Meteorológica: {df_meteo[cols_sensor_meteo].isna().sum().sum()}")
print(f"Nulos restantes nos Inversores (principais): {df_inv[['TOTALACTIVEPOWER', 'INTERNALAIRTEMPERATURE', 'MPPT1VOLTAGE']].isna().sum().sum()}")

idx_erro = df_inv_raw[df_inv_raw['TOTALACTIVEPOWER'] > 150000].index[0]
pskey_ex = df_inv_raw.loc[idx_erro, 'PSKEY']
time_ex = pd.to_datetime(df_inv_raw.loc[idx_erro, 'DEVICETIME'])
val_depois = df_inv.loc[(df_inv['PSKEY'] == pskey_ex) & (df_inv['DEVICETIME'] == time_ex), 'TOTALACTIVEPOWER'].values[0]

print(f"\nExemplo de reconstrução ({pskey_ex} em {time_ex}):")
print(f" -> Antes (Cru):    {df_inv_raw.loc[idx_erro, 'TOTALACTIVEPOWER']:,.2f} W")
print(f" -> Depois (Limpo): {val_depois:,.2f} W")


# ==============================================================================
# FASE 3: INTEGRAÇÃO E FEATURE ENGINEERING
# ==============================================================================

# ------------------------------------------------------------------------------
# 3.1 Junção (Merge) entre Inversores e Estação Meteorológica
# ------------------------------------------------------------------------------
#    Junção Temporal (Etapa 3.1): Optou-se por 'inner join' em 'DEVICETIME' porque
#    todos os indicadores de desempenho dependem simultaneamente da geração elétrica
#    do inversor e da irradiância solar medida pela estação no mesmo instante.
#    Das 90.540 leituras dos inversores, 90.300 encontraram correspondência exata;
#    240 leituras (de 11 inversores em ~22 timestamps) ficaram sem par devido a
#    breves falhas de comunicação/registro do datalogger da estação meteorológica.

timestamps_inv = set(df_inv['DEVICETIME'])
timestamps_meteo = set(df_meteo['DEVICETIME'])
timestamps_sem_par = timestamps_inv - timestamps_meteo

df_merged = pd.merge(df_inv, df_meteo, on='DEVICETIME', how='inner')
leituras_orfas_inv = len(df_inv) - len(df_merged)

print("=== 3.1 JUNÇÃO DE TABELAS (INVERSORES + ESTAÇÃO) ===")
print(f"Leituras nos Inversores: {len(df_inv)} | Estação Meteorológica: {len(df_meteo)}")
print(f"Leituras combinadas (inner join): {len(df_merged)}")
print(f"Leituras de inversores sem correspondência na estação: {leituras_orfas_inv} ({len(timestamps_sem_par)} timestamps ausentes na estação)")

# ------------------------------------------------------------------------------
# 3.2 Colunas Calculadas Obrigatórias e Atributos Auxiliares
# ------------------------------------------------------------------------------
# 2. Colunas Calculadas Obrigatórias:
#    - Antes do cálculo de 'pr_intervalo', tratamos nulos e protegemos os
#      denominadores contra divisão por zero, garantindo ausência de NaN e Inf.
#    - 'potencia_instalada_kwp': Estimada individualmente por inversor (PSKEY)
#      pela mediana da razão DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION nas
#      leituras com SLOPEDAILYIRRADIATION > 500 (evitando distorção de baixa radiação).
#    - 'potencia_ativa_kw': Conversão direta de TOTALACTIVEPOWER (W -> kW).
#    - 'pr_intervalo': Calculado exclusivamente quando SLOPETRANSIENTIRRADIATION >= 200 W/m²
#      para eliminar ruído numérico de amanhecer/entardecer e período noturno.
#    - 'hora_decimal': Representação contínua do horário (hora + minuto / 60).
#    - Variáveis auxiliares físicas e estruturais: DELTA_TEMP_MODULO, EFICIENCIA_INV,
#      CAIXA, ENDERECO e INV_ID.

# Identificação estrutural e temporal
partes_pskey = df_merged['PSKEY'].str.split('_', expand=True)
df_merged['CAIXA'] = partes_pskey[2].astype(int)
df_merged['ENDERECO'] = partes_pskey[3].astype(int)
df_merged['INV_ID'] = df_merged['CAIXA'].astype(str) + '_' + df_merged['ENDERECO'].astype(str)
df_merged['DATA'] = pd.to_datetime(df_merged['DEVICETIME'].dt.date)

# 1) hora_decimal (h): hora + minuto / 60, a partir de DEVICETIME
df_merged['hora_decimal'] = df_merged['DEVICETIME'].dt.hour + df_merged['DEVICETIME'].dt.minute / 60.0

# 2) potencia_instalada_kwp (kWp): mediana de DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION
#    por inversor (PSKEY), considerando leituras com SLOPEDAILYIRRADIATION > 500
mask_pot_inst = (
    (df_merged['SLOPEDAILYIRRADIATION'] > 500) &
    (df_merged['DAILYYIELDTHEORETICAL'].notna()) &
    (df_merged['SLOPEDAILYIRRADIATION'].notna())
)
df_pot_temp = df_merged.loc[mask_pot_inst, ['PSKEY', 'DAILYYIELDTHEORETICAL', 'SLOPEDAILYIRRADIATION']].copy()
df_pot_temp['pot_calc'] = df_pot_temp['DAILYYIELDTHEORETICAL'] / df_pot_temp['SLOPEDAILYIRRADIATION']
mapa_potencia_kwp = df_pot_temp.groupby('PSKEY')['pot_calc'].median()

df_merged['potencia_instalada_kwp'] = df_merged['PSKEY'].map(mapa_potencia_kwp)
# Fallback de segurança caso algum inversor não tenha atingido SLOPEDAILYIRRADIATION > 500
df_merged['potencia_instalada_kwp'] = df_merged['potencia_instalada_kwp'].fillna(df_merged['potencia_instalada_kwp'].median())

print("\nPotência instalada estimada por inversor (potencia_instalada_kwp):")
print(mapa_potencia_kwp.round(2).to_string())

# 3) potencia_ativa_kw (kW): TOTALACTIVEPOWER / 1000 (protegida contra nulos)
df_merged['potencia_ativa_kw'] = df_merged['TOTALACTIVEPOWER'].fillna(0).clip(lower=0) / 1000.0

# 4) pr_intervalo (0 a 1): somente quando SLOPETRANSIENTIRRADIATION >= 200 W/m²
irrad_poa = df_merged['SLOPETRANSIENTIRRADIATION'].fillna(0).clip(lower=0)
pot_teorica_kw = df_merged['potencia_instalada_kwp'] * (irrad_poa / 1000.0)

df_merged['pr_intervalo'] = np.where(
    (irrad_poa >= 200) & (pot_teorica_kw > 0),
    (df_merged['potencia_ativa_kw'] / pot_teorica_kw).clip(0, 1.2),
    np.nan
)

# Atributos físicos auxiliares para diagnóstico e modelagem
df_merged['DELTA_TEMP_MODULO'] = df_merged['TEMPPVMODULE'] - df_merged['AMBIENTTEMPERATURE']
p_dc_kw = df_merged['TOTALDCPOWER'].fillna(0).clip(lower=0) / 1000.0
df_merged['EFICIENCIA_INV'] = np.where(p_dc_kw > 0.1, (df_merged['potencia_ativa_kw'] / p_dc_kw).clip(0, 1.0), 0.0)

# Garantia de ausência de valores infinitos (inf) nas colunas calculadas
cols_obrigatorias = ['potencia_instalada_kwp', 'potencia_ativa_kw', 'pr_intervalo', 'hora_decimal']
assert not np.isinf(df_merged[cols_obrigatorias].fillna(0)).any().any(), "Erro: valores infinitos detectados!"

# Recorte operacional válido para PR e classificação (SLOPETRANSIENTIRRADIATION >= 200 W/m²)
df_valido = df_merged[df_merged['SLOPETRANSIENTIRRADIATION'] >= 200].copy().reset_index(drop=True)
assert not df_valido[cols_obrigatorias].isna().any().any(), "Erro: nulos na janela válida!"

# ------------------------------------------------------------------------------
# 3.3 Variável Alvo 'baixa_performance' e Gráfico de Desbalanceamento
# ------------------------------------------------------------------------------
#    Variável Alvo 'baixa_performance' e Desbalanceamento:
#    - Definida na janela válida (SLOPETRANSIENTIRRADIATION >= 200 W/m²) como 1
#      quando pr_intervalo < 0.70 e 0 caso contrário. O gráfico de barras evidencia
#      o desbalanceamento das classes, fundamentando o uso de SMOTE na Fase 6.

# 5) baixa_performance (0 ou 1): 1 se pr_intervalo < 0.70; 0 caso contrário
df_valido['baixa_performance'] = np.where(df_valido['pr_intervalo'] < 0.70, 1, 0)
df_merged['baixa_performance'] = np.where(
    (df_merged['SLOPETRANSIENTIRRADIATION'] >= 200) & (df_merged['pr_intervalo'] < 0.70),
    1,
    0
)

contagem_alvo = df_valido['baixa_performance'].value_counts().sort_index()
pct_alvo = df_valido['baixa_performance'].value_counts(normalize=True).sort_index() * 100

print("\n=== 3.3 DISTRIBUIÇÃO DO ALVO (baixa_performance | Irrad >= 200 W/m²) ===")
print(f"Classe 0 (Operação Normal):    {contagem_alvo[0]} registros ({pct_alvo[0]:.2f}%)")
print(f"Classe 1 (Baixa Performance):  {contagem_alvo[1]} registros ({pct_alvo[1]:.2f}%)")

plt.figure(figsize=(8, 5))
ax = sns.barplot(
    x=['0 - Operação Normal', '1 - Baixa Performance'],
    y=contagem_alvo.values,
    palette=['#2b7bba', '#d95f02']
)
for i, (qtd, pct) in enumerate(zip(contagem_alvo.values, pct_alvo.values)):
    ax.text(i, qtd + (contagem_alvo.max() * 0.02), f"{qtd:,}\n({pct:.2f}%)", ha='center', fontweight='bold')

ax.set_title('Distribuição da Variável Alvo (baixa_performance) - Irradiância >= 200 W/m²')
ax.set_ylabel('Quantidade de Leituras (5 min)')
ax.set_ylim(0, contagem_alvo.max() * 1.18)
plt.tight_layout()
plt.savefig('fase3_alvo_desbalanceamento.png', dpi=150, bbox_inches='tight')
# plt.show()

# ------------------------------------------------------------------------------
# 3.4 Validação Cruzada contra o SCADA (Energia Diária e PR Diário)
# ------------------------------------------------------------------------------
#    Validação Cruzada contra o SCADA:
#    - Energia diária calculada por (a) contador TODAYYIELD e (b) integração
#      potencia_ativa_kw * (5/60) h, confrontadas com a energia oficial diária do
#      SCADA, além da comparação entre o PR diário calculado e PLANTPR.

# Método (a): Energia diária pelo contador acumulado TODAYYIELD (Wh -> kWh)
energia_metodo_a = (
    df_merged.groupby(['DATA', 'PSKEY'])['TODAYYIELD'].max()
    .groupby('DATA').sum() / 1000.0
).reset_index(name='ENERGIA_A_TODAYYIELD_KWH')

# Método (b): Energia diária somando potencia_ativa_kw * (5/60) h
df_merged['ENERGIA_INTERVALO_KWH'] = df_merged['potencia_ativa_kw'] * (5.0 / 60.0)
energia_metodo_b = (
    df_merged.groupby('DATA')['ENERGIA_INTERVALO_KWH'].sum()
    .reset_index(name='ENERGIA_B_POTENCIA_KWH')
)

# Potência instalada total da usina (soma das potências individuais estimadas em kWp)
potencia_total_usina_kwp = mapa_potencia_kwp.sum()
irrad_diaria_kwh_m2 = (
    df_meteo.assign(DATA=pd.to_datetime(df_meteo['DEVICETIME'].dt.date))
    .groupby('DATA')['SLOPETRANSIENTIRRADIATION']
    .apply(lambda s: (s * (5.0 / 60.0)).sum() / 1000.0)
    .reset_index(name='HSP_POA_KWH_M2')
)

# Identifica automaticamente a coluna de energia diária em df_diario
col_energia_scada = [c for c in df_diario.columns if ('YIELD' in c or 'ENERGY' in c) and 'TOTAL' not in c][0]

df_val_scada = (
    df_diario[['DATA', col_energia_scada, 'PLANTPR']]
    .merge(energia_metodo_a, on='DATA', how='inner')
    .merge(energia_metodo_b, on='DATA', how='inner')
    .merge(irrad_diaria_kwh_m2, on='DATA', how='inner')
)

df_val_scada['PR_CALCULADO'] = df_val_scada['ENERGIA_B_POTENCIA_KWH'] / (potencia_total_usina_kwp * df_val_scada['HSP_POA_KWH_M2'])
df_val_scada['DIF_A_VS_SCADA_PCT'] = (df_val_scada['ENERGIA_A_TODAYYIELD_KWH'] - df_val_scada[col_energia_scada]) / df_val_scada[col_energia_scada] * 100
df_val_scada['DIF_B_VS_SCADA_PCT'] = (df_val_scada['ENERGIA_B_POTENCIA_KWH'] - df_val_scada[col_energia_scada]) / df_val_scada[col_energia_scada] * 100
df_val_scada['DIF_PR_ABS'] = df_val_scada['PR_CALCULADO'] - df_val_scada['PLANTPR']

print("\n=== 3.4 VALIDAÇÃO CRUZADA CONTRA O SCADA (ENERGIA E PR DIÁRIO) ===")
print(f"Potência instalada total estimada da usina: {potencia_total_usina_kwp:.2f} kWp")
print(f"Coluna de energia do SCADA comparada: '{col_energia_scada}'")
print(f"Erro médio absoluto - Método (a) TODAYYIELD vs {col_energia_scada}: {df_val_scada['DIF_A_VS_SCADA_PCT'].abs().mean():.2f}%")
print(f"Erro médio absoluto - Método (b) Potência*5min vs {col_energia_scada}: {df_val_scada['DIF_B_VS_SCADA_PCT'].abs().mean():.2f}%")
print(f"Diferença média absoluta - PR Calculado vs PLANTPR (SCADA): {df_val_scada['DIF_PR_ABS'].abs().mean():.4f}")
print("\nAmostra dos 5 primeiros dias da validação SCADA:")
print(df_val_scada[['DATA', col_energia_scada, 'ENERGIA_A_TODAYYIELD_KWH', 'ENERGIA_B_POTENCIA_KWH', 'PLANTPR', 'PR_CALCULADO']].head().to_string(index=False))


#===============================================================================
# FASE 4: CORRELAÇÃO CLIMA × GERAÇÃO E ANÁLISE DE PERFORMANCE
# ==============================================================================

# * **Compatibilidade de nomenclatura (`df_integrado` e `df_sol`):** Criação de cópias de 
# referência a partir de `df_merged` e `df_valido` (gerados na Fase 3) para manter 
# os nomes esperados nas etapas analíticas sem alterar o pipeline anterior.
# * **Recorte operacional diurno (`df_sol`, irradiância >= 200 W/m²):** Execução das 
# correlações, dispersão e PR médio por inversor apenas no período útil de sol, 
# evitando que leituras zeradas à noite inflacionem artificialmente as correlações 
# lineares e distorçam a média de eficiência dos inversores.
# * **Base completa (`df_integrado`) para energia mensal:** No ranking final, integração 
# da energia total sobre todos os intervalos do mês (incluindo início da manhã e fim de 
# tarde abaixo de 200 W/m²) para não descartar energia real produzida.

#------------------------------------------------------------------------------------
# 4.1 Mapa de calor de correlação de Pearson (>= 10 variáveis)
#------------------------------------------------------------------------------------

# * **Seleção de 12 variáveis representativas:** Inclusão simultânea de grandezas climáticas
# (irradiâncias inclinada e horizontal, temperaturas ambiente e do módulo, vento), 
# telemetria elétrica (tensão, corrente, potências CC/CA) e indicadores de desempenho 
# (`pr_intervalo`, `hora_decimal`) para mapear os direcionadores da geração e detectar 
# colinearidades fortes antes da modelagem.
# * **Coeficiente de Pearson com escala centralizada (`center=0`):** Uso do mapa 
# divergente `coolwarm` com valores anotados (`fmt='.2f'`) para distinguir rapidamente 
# relações positivas, negativas e nulas.

# Compatibilidade com os nomes gerados na Fase 3
df_integrado = df_merged.copy()
df_sol = df_valido.copy()

cols_corr = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION', 'AMBIENTTEMPERATURE',
    'TEMPPVMODULE', 'WINDSPEED', 'INTERNALAIRTEMPERATURE', 'MPPT1VOLTAGE',
    'MPPT1CURRENT', 'TOTALDCPOWER', 'potencia_ativa_kw', 'pr_intervalo', 'hora_decimal'
]
plt.figure(figsize=(12, 9))
sns.heatmap(df_sol[cols_corr].corr(method='pearson'), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Matriz de Correlação de Pearson - Clima, Telemetria e Performance')
plt.tight_layout()
plt.savefig('fase4_Matriz de Correlação de Pearson.png', dpi=150, bbox_inches='tight')
#plt.show()

#------------------------------------------------------------------------------------
# 4.2 Dispersão Irradiância no Plano vs. Potência Ativa (Regimes Operacionais)
#------------------------------------------------------------------------------------
#
# * **Amostragem aleatória reprodutível (`n=15000`, `random_state=42`):** Redução 
# controlada da densidade de pontos com transparência (`alpha=0.4` e `s=15`) para 
# evitar sobreposição excessiva (*overplotting*) e tornar nítida a separação visual 
# entre operação normal, *clipping*, *curtailment* e falhas.
# * **Codificação cromática por `baixa_performance`:** Separação binária em azul 
# (`0` = normal) e vermelho (`1` = baixa performance) para evidenciar os patamares 
# anômalos sob alta irradiância.

amostra_disp = df_sol.sample(n=15000, random_state=RANDOM_STATE)
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=amostra_disp, x='SLOPETRANSIENTIRRADIATION', y='potencia_ativa_kw',
    hue='baixa_performance', palette={0: '#1f77b4', 1: '#d62728'}, alpha=0.4, s=15
)
plt.title('Dispersão Irradiância POA × Potência Ativa: Regimes de Operação')
plt.xlabel('Irradiância no Plano (W/m²)')
plt.ylabel('Potência Ativa (kW)')
plt.legend(title='Baixa Performance')
plt.savefig('fase4_baixa_performance.png', dpi=150, bbox_inches='tight')
#plt.show()

#------------------------------------------------------------------------------------------
# ## 4.3 Energia Diária × Irradiação Diária
#------------------------------------------------------------------------------------------

# * **Conversão de escala para MWh (`/ 1e6`):** Ajuste da unidade de `DAILYYIELDOFPLANT` 
# para facilitar a leitura do eixo vertical no resumo diário da usina.
# * **Rotulagem seletiva de dias críticos (`PLANTPR < 0.72`):** Anotação automática em 
# vermelho apenas das datas abaixo do limiar de 72% de rendimento, evitando poluição visual 
# e destacando os dias afetados por perda sistêmica.

corr_diaria = df_diario['DAILYIRRADIATION'].corr(df_diario['DAILYYIELDOFPLANT'])
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_diario, x='DAILYIRRADIATION', y=df_diario['DAILYYIELDOFPLANT'] / 1e6, s=80)
for _, r in df_diario[df_diario['PLANTPR'] < 0.72].iterrows():
    plt.annotate(r['DATA'].strftime('%d/%m'), (r['DAILYIRRADIATION'] + 80, r['DAILYYIELDOFPLANT'] / 1e6), color='red', fontweight='bold')
plt.title(f'Energia Diária vs. Irradiação Diária (Pearson r = {corr_diaria:.3f})')
plt.xlabel('Irradiação Diária POA (Wh/m²)')
plt.ylabel('Energia Diária da Usina (MWh)')
plt.savefig('fase4_energia_vs_irradiacao_diaria.png', dpi=150, bbox_inches='tight')
#plt.show()

#--------------------------------------------------------------------------
# ## 4.4 Mapa de Calor: PR Diário por Inversor
#--------------------------------------------------------------------------

# * **Identificador curto (`INV_CURTO`) e matriz `pivot_table` (`20 × 31`):** Remoção do 
# prefixo fixo `2093517_1_` para melhorar a legibilidade do eixo vertical e cruzamento 
# de cada inversor contra os 31 dias de outubro pela média diária de `pr_intervalo`.
# * **Escala divergente padronizada (`RdYlGn`, `vmin=0.45`, `vmax=0.86`):** Fixação dos 
# limites de cor para permitir distinguir visualmente eventos sistêmicos (colunas inteiras 
# amareladas) de falhas pontuais por equipamento (células ou linhas isoladas em vermelho).

df_sol['DIA_NUM'] = df_sol['DEVICETIME'].dt.day
df_sol['INV_CURTO'] = df_sol['PSKEY'].str.replace('2093517_1_', '', regex=False)
pr_heatmap = df_sol.pivot_table(index='INV_CURTO', columns='DIA_NUM', values='pr_intervalo', aggfunc='mean')

plt.figure(figsize=(16, 8))
sns.heatmap(pr_heatmap, cmap='RdYlGn', vmin=0.45, vmax=0.86, annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Mapa de Calor do Performance Ratio (PR) Diário por Inversor - Outubro/2026')
plt.xlabel('Dia de Outubro de 2026')
plt.ylabel('Inversor (Caixa_Endereço)')
plt.tight_layout()
plt.savefig('fase4_mapa_de_Calor.png', dpi=150, bbox_inches='tight')
#plt.show()

#-----------------------------------------------------------------------------------------
# ## 4.5 Ranking Consolidado dos 20 Inversores
#-----------------------------------------------------------------------------------------

# * **Normalização por produtividade específica (`energia_mes_kwh / potencia_instalada_kwp`):
# ** Divisão da energia mensal pela potência nominal estimada de cada inversor para permitir
# comparação justa entre equipamentos.
# * **Disponibilidade medida no recorte diurno (`df_sol`):** Cálculo do percentual de 
# intervalos com `TOTALACTIVEPOWER > 0` apenas quando há irradiância suficiente para operar 
# (`>= 200 W/m²`), ordenando o ranking por `pr_mensal` crescente para priorizar a 
# manutenção dos piores desempenhos.

ranking = df_integrado.groupby('PSKEY').agg(
    energia_mes_kwh=('TOTALACTIVEPOWER', lambda s: (s * (5.0 / 60.0)).sum() / 1000.0),
    potencia_instalada_kwp=('potencia_instalada_kwp', 'first')
)
ranking['produtividade_kwh_kwp'] = ranking['energia_mes_kwh'] / ranking['potencia_instalada_kwp']
ranking['pr_mensal'] = df_sol.groupby('PSKEY')['pr_intervalo'].mean()
ranking['disponibilidade_pct'] = (
    df_sol.groupby('PSKEY')['TOTALACTIVEPOWER'].apply(lambda s: (s > 0).mean() * 100)
)
ranking = ranking.sort_values('pr_mensal', ascending=True)
print("\nRanking dos 20 Inversores (ordenado do menor para o maior PR mensal):")
print(ranking.round(3).to_string())

# Grafico de linhas do PR horário de todos os 20 inversores no dia 26/10
dia_escolhido = df_sol[df_sol['DEVICETIME'].dt.day == 26]
todos_inversores = sorted(dia_escolhido['INV_CURTO'].unique())
cores_20 = plt.cm.tab20(np.linspace(0, 1, len(todos_inversores)))

figura, eixo = plt.subplots(figsize=(12, 5.5))
for inversor, cor in zip(todos_inversores, cores_20):
    leituras = dia_escolhido[dia_escolhido['INV_CURTO'] == inversor].sort_values('hora_decimal')
    eixo.plot(leituras['hora_decimal'], leituras['pr_intervalo'], linewidth=1.4, alpha=0.85, color=cor, label=inversor)

eixo.axhline(0.70, color='#333333', linestyle='--', linewidth=1)
eixo.set_xlabel('Hora do dia')
eixo.set_ylabel('PR do intervalo')
eixo.set_title('26/10: PR Horário de Todos os 20 Inversores')
eixo.legend(ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left')
eixo.grid(alpha=0.25)
eixo.spines[['top', 'right']].set_visible(False)

figura.tight_layout()
figura.savefig('fase4_pr_todos_20_cores.png', dpi=150)
#plt.close(figura)
abaixo_070 = dia_escolhido[dia_escolhido['pr_intervalo'] < 0.70]['INV_CURTO'].value_counts()
print("Inversores com PR < 0.70 no dia 26/10:\n", abaixo_070)


# ==============================================================================
# FASE 5: REGRESSÃO — MODELO DE GERAÇÃO ESPERADA
# ==============================================================================
# * **Treinamento estrito em intervalos saudáveis (`baixa_performance == 0`):** Filtragem 
# de `df_sol` (irradiância >= 200 W/m²) apenas para operação normal. Esse recorte garante 
# que o regressor aprenda a curva física ideal de geração da usina sem ser contaminado por 
# falhas, cortes de rede (*curtailment*) ou paradas.
# * **Seleção exclusiva de preditoras climáticas, temporais e nominais (`colunas_clima`):
# ** Uso de irradiâncias, temperaturas, vento, `hora_decimal` e `potencia_instalada_kwp` 
# para prever `potencia_ativa_kw`. As saídas elétricas do inversor (correntes, tensão, 
# potência DC e contadores) ficam de fora por refletirem diretamente o estado de falha do 
# equipamento, o que causaria vazamento de informação (*data leakage*) e mascararia a perda 
# real.
# * **Divisão treino/teste (80/20) sem `stratify` e uso de `make_pipeline` no 
# KNN:** Separação reprodutível (`random_state=42`) com `test_size=0.20` 
# (sem estratificação por ser alvo numérico contínuo) e encapsulamento do 
# `StandardScaler()` dentro de `make_pipeline` exclusivamente para o `KNeighborsRegressor`, 
# evitando vazamento de escala do conjunto de teste.

# 5.1 Filtro estrito: intervalos diurnos (>= 200 W/m²) saudáveis (baixa_performance == 0)
usina_saudavel = df_sol[df_sol['baixa_performance'] == 0].copy()

colunas_clima = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION',
    'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED',
    'hora_decimal', 'potencia_instalada_kwp'
]
alvo_potencia = 'potencia_ativa_kw'

clima_treino, clima_teste, potencia_treino, potencia_teste = train_test_split(
    usina_saudavel[colunas_clima], usina_saudavel[alvo_potencia],
    test_size=0.20, random_state=42
)
# ## 5.2 Otimização de Hiperparâmetros (`KNeighborsRegressor` vs. `DecisionTreeRegressor`)
#
## * **Função padronizada de avaliação (`medir_regressor`):** Ajuste de cada candidato 
# apenas em `clima_treino` e cálculo conjunto de `MAE`, `RMSE` e `R²` em treino e teste 
# para diagnosticar *underfitting* e superajuste (*overfitting*).
# * **Varredura de vizinhos (`n_neighbors`) e profundidade (`max_depth`):** Teste de 
# 5 valores para o KNN (`1, 3, 9, 15, 25`) e 5 cenários para a Árvore (`4, 8, 12, 16, None`) 
# para identificar o ponto de equilíbrio antes da escolha final.

def medir_regressor(nome, modelo):
    modelo.fit(clima_treino, potencia_treino)
    previsto_treino = modelo.predict(clima_treino)
    previsto_teste = modelo.predict(clima_teste)
    return {
        'modelo': nome,
        'mae_treino': mean_absolute_error(potencia_treino, previsto_treino),
        'mae_teste': mean_absolute_error(potencia_teste, previsto_teste),
        'rmse_treino': root_mean_squared_error(potencia_treino, previsto_treino),
        'rmse_teste': root_mean_squared_error(potencia_teste, previsto_teste),
        'r2_treino': r2_score(potencia_treino, previsto_treino),
        'r2_teste': r2_score(potencia_teste, previsto_teste)
    }

linhas_regressao = []
for quantidade_vizinhos in [1, 3, 9, 15, 25]:
    linhas_regressao.append(medir_regressor(
        f'knn K={quantidade_vizinhos}',
        make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=quantidade_vizinhos, n_jobs=-1))
    ))

for profundidade in [4, 8, 12, 16, None]:
    linhas_regressao.append(medir_regressor(
        f'arvore max_depth={profundidade}',
        DecisionTreeRegressor(max_depth=profundidade, random_state=42)
    ))

tabela_regressao = pd.DataFrame(linhas_regressao)
print("\nResultados Comparativos de Regressão:")
print(tabela_regressao.round(4).to_string(index=False))

# ## 5.3 Estimativa de Energia Perdida e Impacto Financeiro (`baixa_performance == 1`)
# * **Modelo campeão (`DecisionTreeRegressor(max_depth=12)`):** Escolha do regressor com 
# melhor equilíbrio entre viés e variância no teste para estimar a `potencia_esperada_kw` 
# nos intervalos anômalos (`baixa_performance == 1`).
# * **Piso zero na perda (`clip(lower=0)`):** Garantia de que ruídos positivos de previsão 
# não gerem perdas negativas artificiais.
# * **Integração energética (`5/60 h`) e valoração financeira (`R$ 0,50/kWh`):** Cálculo da 
# energia perdida por inversor (`perdas_por_inversor`), total mensal em `kWh` e `R$`, e 
# custo médio por Falso Negativo (`custo_medio_fn`) para a Fase 7.

regressor_escolhido = DecisionTreeRegressor(max_depth=12, random_state=42).fit(clima_treino, potencia_treino)

intervalos_baixa_perf = df_sol[df_sol['baixa_performance'] == 1].copy()
intervalos_baixa_perf['potencia_esperada_kw'] = regressor_escolhido.predict(intervalos_baixa_perf[colunas_clima])
intervalos_baixa_perf['potencia_perdida_kw'] = (
    intervalos_baixa_perf['potencia_esperada_kw'] - intervalos_baixa_perf['potencia_ativa_kw']
).clip(lower=0)
intervalos_baixa_perf['energia_perdida_kwh'] = intervalos_baixa_perf['potencia_perdida_kw'] * (5.0 / 60.0)
intervalos_baixa_perf['perda_reais'] = intervalos_baixa_perf['energia_perdida_kwh'] * 0.50

perdas_por_inversor = intervalos_baixa_perf.groupby('PSKEY').agg(
    intervalos_baixa_perf=('baixa_performance', 'count'),
    energia_perdida_kwh=('energia_perdida_kwh', 'sum'),
    prejuizo_reais=('perda_reais', 'sum')
).sort_values('energia_perdida_kwh', ascending=False)

total_kwh_perdido = perdas_por_inversor['energia_perdida_kwh'].sum()
total_reais_perdido = perdas_por_inversor['prejuizo_reais'].sum()
energia_perdida_media_intervalo = intervalos_baixa_perf['energia_perdida_kwh'].mean()
custo_medio_fn = energia_perdida_media_intervalo * 0.50

print("\nEnergia e Receita Perdidas por Inversor (Outubro/2026):")
print(perdas_por_inversor.round(2).to_string())
print(f"\nTOTAL PERDIDO NO MÊS: {total_kwh_perdido:,.2f} kWh | R$ {total_reais_perdido:,.2f}")
print(f"Energia perdida média por intervalo anômalo: {energia_perdida_media_intervalo:.3f} kWh -> Custo médio FN: R$ {custo_medio_fn:.2f}")


# ==============================================================================
# FASE 6: CLASSIFICAÇÃO — DETECTOR DE BAIXA PERFORMANCE
# ==============================================================================

# * **Base diurna completa (`df_sol`, irradiância >= 200 W/m²):** Uso de todos os 
# intervalos diurnos (normais `0` e anômalos `1`), pois o detector precisa aprender a 
# distinguir ambas as classes em operação solar.
# * **Proteção contra vazamento de dados (`colunas_proibidas`):** Exclusão explícita de 
# `potencia_ativa_kw`, `pr_intervalo` e `TOTALDCPOWER`, mantendo apenas variáveis 
# climáticas, temporais, nominais (`potencia_instalada_kwp`) e telemetria auxiliar 
# (`MPPT1VOLTAGE`, `INTERNALAIRTEMPERATURE`). Como `baixa_performance` é definida por 
# `pr_intervalo < 0,70`, manter a potência ou o PR permitiria ao modelo deduzir a resposta 
# pela própria fórmula do alvo.
# * **Divisão estratificada (`test_size=0.20`, `stratify=rotulos`, `random_state=42`):
# ** Garantia de que a proporção da classe minoritária (`baixa_performance == 1`) seja 
# idêntica no treino e no teste.
# * **Tratamento de desbalanceamento restrito ao treino (`upsample` da classe minoritária):
# ** Reamostragem com reposição apenas sobre `atributos_treino` e `rotulos_treino`, 
# mantendo `atributos_teste` intacto para uma avaliação realista.


# 6.1 Separação de atributos e rótulo sem vazamento
colunas_preditoras = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION',
    'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED',
    'INTERNALAIRTEMPERATURE', 'MPPT1VOLTAGE',
    'hora_decimal', 'potencia_instalada_kwp'
]
colunas_proibidas = ['potencia_ativa_kw', 'pr_intervalo', 'TOTALDCPOWER']
alvo_classe = 'baixa_performance'

atributos = df_sol[colunas_preditoras]
rotulos = df_sol[alvo_classe]

atributos_treino, atributos_teste, rotulos_treino, rotulos_teste = train_test_split(
    atributos, rotulos, test_size=0.20, random_state=42, stratify=rotulos
)

# Balanceamento (oversampling da classe minoritária) exclusivamente no conjunto de treino
treino_completo = atributos_treino.copy()
treino_completo[alvo_classe] = rotulos_treino

classe_maioritaria = treino_completo[treino_completo[alvo_classe] == 0]
classe_minoritaria = treino_completo[treino_completo[alvo_classe] == 1]

classe_minoritaria_balanceada = resample(
    classe_minoritaria,
    replace=True,
    n_samples=len(classe_maioritaria),
    random_state=42
)

treino_balanceado = pd.concat([classe_maioritaria, classe_minoritaria_balanceada])
atributos_treino_bal = treino_balanceado[colunas_preditoras]
rotulos_treino_bal = treino_balanceado[alvo_classe]

print(f"Proporção classe 1 no teste (intacto): {rotulos_teste.mean():.2%}")
print(f"Proporção classe 1 no treino balanceado: {rotulos_treino_bal.mean():.2%}")

# ## 6.2 Otimização de Hiperparâmetros e Curva Treino × Teste (`F1` da Classe 1)
#
# * **Régua de referência (`DummyClassifier(strategy='most_frequent')`):
# ** Inclusão do detector preguiçoso para demonstrar por que a acurácia isolada engana 
# em bases desbalanceadas.
# * **Encapsulamento do `StandardScaler` via `make_pipeline` no KNN:** Padronização 
# aplicada exclusivamente nos modelos baseados em distância (`KNeighborsClassifier`), 
# evitando que a escala da irradiância (centenas de W/m²) domine variáveis como 
# temperatura e hora.
# * **Varredura de complexidade (`max_depth` e `n_neighbors`) pelo `F1-Score` da 
# classe 1:** Avaliação em treino e teste para detectar superajuste (`max_depth=None` e 
# `n_neighbors=1`) e selecionar o ponto de equilíbrio antes da avaliação detalhada.

linhas_curva_clf = []

for profundidade in [2, 4, 6, 8, 12, None]:
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=42)
    arvore.fit(atributos_treino_bal, rotulos_treino_bal)
    linhas_curva_clf.append({
        'modelo': 'arvore',
        'parametro': f'max_depth={profundidade}',
        'f1_treino': f1_score(rotulos_treino_bal, arvore.predict(atributos_treino_bal)),
        'f1_teste': f1_score(rotulos_teste, arvore.predict(atributos_teste))
    })

for quantidade_vizinhos in [1, 3, 5, 9, 15, 31]:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=quantidade_vizinhos, n_jobs=-1))
    knn.fit(atributos_treino_bal, rotulos_treino_bal)
    linhas_curva_clf.append({
        'modelo': 'knn',
        'parametro': f'n_neighbors={quantidade_vizinhos}',
        'f1_treino': f1_score(rotulos_treino_bal, knn.predict(atributos_treino_bal)),
        'f1_teste': f1_score(rotulos_teste, knn.predict(atributos_teste))
    })

curva_classificacao = pd.DataFrame(linhas_curva_clf)
curva_classificacao['diferenca_overfit'] = curva_classificacao['f1_treino'] - curva_classificacao['f1_teste']
print("\nCurva de Otimização Treino vs. Teste (F1 Classe 1):")
print(curva_classificacao.round(4).to_string(index=False))

# ## 6.3 Comparação Final, Matrizes de Confusão e Interpretabilidade da Árvore
#
# * **Confronto direto entre `baseline`, `KNN` e `Árvore` no mesmo conjunto de teste:** Consolidação de `acuracia`, `precisao_1`, `recall_1`, `f1_teste`, `alarmes_falsos` (`FP`) e `falhas_perdidas` (`FN`) para fundamentar a decisão técnica e de negócio.
# * **Visualização pareada das matrizes de confusão (`fase6_matrizes_confusao.png`):** Uso de `ConfusionMatrixDisplay.from_predictions` lado a lado para comparar o padrão de erros entre KNN e Árvore de Decisão.
# * **Extração de regras legíveis e importância de atributos (`export_text` e `feature_importances_`):** Inspeção das condições físicas aprendidas pela árvore para validar a coerência operacional dos alertas.

modelo_baseline = DummyClassifier(strategy='most_frequent').fit(atributos_treino, rotulos_treino)
modelo_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)).fit(
    atributos_treino_bal, rotulos_treino_bal
)
modelo_arvore = DecisionTreeClassifier(max_depth=8, random_state=42).fit(
    atributos_treino_bal, rotulos_treino_bal
)

finalistas_clf = {
    'Baseline (Most Frequent)': modelo_baseline,
    'KNN (K=5, Padronizado)': modelo_knn,
    'Árvore (max_depth=8)': modelo_arvore
}

linhas_quadro_clf = []
for nome_modelo, modelo in finalistas_clf.items():
    previsto_teste = modelo.predict(atributos_teste)
    tn, fp, fn, tp = confusion_matrix(rotulos_teste, previsto_teste, labels=[0, 1]).ravel()
    linhas_quadro_clf.append({
        'modelo': nome_modelo,
        'acuracia': (tn + tp) / (tn + fp + fn + tp),
        'precisao_1': precision_score(rotulos_teste, previsto_teste, zero_division=0),
        'recall_1': recall_score(rotulos_teste, previsto_teste, zero_division=0),
        'f1_teste': f1_score(rotulos_teste, previsto_teste, zero_division=0),
        'VN': tn,
        'FP (alarmes_falsos)': fp,
        'FN (falhas_perdidas)': fn,
        'VP': tp
    })

tabela_final_classificacao = pd.DataFrame(linhas_quadro_clf)
print("\nQuadro Comparativo Final dos Classificadores (Teste):")
print(tabela_final_classificacao.round(4).to_string(index=False))

# Gráfico das Matrizes de Confusão lado a lado
previsoes_knn = modelo_knn.predict(atributos_teste)
previsoes_arvore = modelo_arvore.predict(atributos_teste)

figura, eixos = plt.subplots(1, 2, figsize=(11, 4.5))
for eixo, (titulo_clf, preds) in zip(
    eixos, [('KNN (K=5)', previsoes_knn), ('Árvore (max_depth=8)', previsoes_arvore)]
):
    ConfusionMatrixDisplay.from_predictions(
        rotulos_teste, preds, labels=[0, 1],
        display_labels=['Normal (0)', 'Baixa Perf (1)'],
        cmap='Blues', colorbar=False, ax=eixo
    )
    eixo.set_title(titulo_clf)
    eixo.set_xlabel('Previsto')
    eixo.set_ylabel('Real')

figura.tight_layout()
figura.savefig('fase6_matrizes_confusao.png', dpi=150)
#plt.show()

# Interpretabilidade: Importância das variáveis e primeiras regras da Árvore
importancias_clf = pd.Series(
    modelo_arvore.feature_importances_, index=colunas_preditoras
).sort_values(ascending=False)
print("\nImportância das Variáveis na Árvore de Classificação:")
print(importancias_clf.round(4).to_string())

arvore_legivel = DecisionTreeClassifier(max_depth=3, random_state=42).fit(
    atributos_treino_bal, rotulos_treino_bal
)
print("\nPrimeiras Regras de Decisão (Profundidade 3):")
print(export_text(arvore_legivel, feature_names=colunas_preditoras))