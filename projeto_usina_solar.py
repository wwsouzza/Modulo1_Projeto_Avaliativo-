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
    accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.tree import export_text
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.dummy import DummyRegressor
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import plot_tree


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
espacos_dia = (df_diario_teste == ' ').sum().sum()

print(f"Total de células com espaço em branco (' ') não detectadas como NaN:")
print(f"  - Estação Meteorológica: {espacos_meteo} células (ex.: UUID = {repr(df_meteo_teste['UUID'].iloc[0])})")
print(f"  - Inversores: {espacos_inv} células (ex.: UUID = {repr(df_inv_teste['UUID'].iloc[0])})")
print(f"  - Usina diário: {espacos_dia} células")

print("\n=== DIAGNÓSTICO 3: ORDENAÇÃO DECRESCENTE DAS DATAS ===")
print(f"Usina Diário -> Primeira linha: {df_diario_teste['DATA'].iloc[0]} | Última linha: {df_diario_teste['DATA'].iloc[-1]}")
print(f"Inversores   -> Primeira linha: {df_inv_teste['DEVICETIME'].iloc[0]} | Última linha: {df_inv_teste['DEVICETIME'].iloc[-1]}")


# 1.2 Carga Corrigida (Aplicando na_values e skipfooter)
#    - Aplicou-se na_values=[' ', ''] para converter células vazias em NaN nativo.
#    - Aplicou-se skipfooter=1 com engine='python' na estação para ignorar a linha final.
#    - As tabelas carregadas foram nomeadas com sufixo '_raw' para manter os dados
#      originais intactos para auditoria "antes vs. depois" na Fase 2.
na_tokens = [' ', '']

df_diario_raw = pd.read_csv('usina_diario_out2026.csv', na_values=na_tokens)
df_meteo_raw = pd.read_csv('estacao_meteorologica_5min_out2026.csv', na_values=na_tokens,
    skipfooter=1, engine='python')
df_inv_raw = pd.read_csv('inversores_5min_out2026.csv', na_values=na_tokens)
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
#    Foram convertidos em NaN para reconstrução posterior. Foi uma decisão de negócio   
df_inv.loc[df_inv['TOTALACTIVEPOWER'] > 150000, 'TOTALACTIVEPOWER'] = np.nan
df_inv.loc[df_inv['INTERNALAIRTEMPERATURE'] > 150, 'INTERNALAIRTEMPERATURE'] = np.nan
df_meteo.loc[df_meteo['AMBIENTTEMPERATURE'] > 70, 'AMBIENTTEMPERATURE'] = np.nan
df_meteo.loc[df_meteo['SLOPETRANSIENTIRRADIATION'] > 1500, 'SLOPETRANSIENTIRRADIATION'] = np.nan

# 2) Ruído (offset) do sensor durante a noite (20h às 04h55 -> 0.0 W/m²)
#    Leituras de irradiância entre 20h e 04h55 foram zeradas (0.0 W/m²) para eliminar
#    o offset elétrico noturno do sensor.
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

# B) Inversores: reconstrução física da potência ativa pelo intervalo real (delta_t),
#    verificação de resets do contador e rastreabilidade via ORIGEM_POTENCIA
#    - P(W) = delta_Wh / delta_t(h), aplicada exclusivamente quando não há reset
#      do contador (delta_wh >= 0) e a lacuna temporal é curta (<= 15 min = 0,25 h),
#      evitando distorções em buracos longos de telemetria.
#    - Lacunas longas (> 15 min) ou primeira leitura do dia utilizam fallback
#      físico em TOTALDCPOWER * 0.98 (eficiência típica do inversor).
#    - A coluna 'ORIGEM_POTENCIA' registra a procedência de cada dado
#      ('original', 'reconstruida_todayyield', 'imputada_dc' ou 'ausente') para auditoria.
df_inv['DIA'] = df_inv['DEVICETIME'].dt.date
df_inv['ORIGEM_POTENCIA'] = np.where(df_inv['TOTALACTIVEPOWER'].notna(), 'original', 'ausente')

dt_horas = df_inv.groupby(['PSKEY', 'DIA'])['DEVICETIME'].diff().dt.total_seconds() / 3600.0
delta_wh = df_inv.groupby(['PSKEY', 'DIA'])['TODAYYIELD'].diff()

mask_rec_valida = (
    df_inv['TOTALACTIVEPOWER'].isna() &
    (delta_wh >= 0) &
    (dt_horas > 0) &
    (dt_horas <= 0.25)
)
potencia_reconstruida = (delta_wh / dt_horas).clip(lower=0, upper=125000)

df_inv.loc[mask_rec_valida, 'TOTALACTIVEPOWER'] = potencia_reconstruida[mask_rec_valida]
df_inv.loc[mask_rec_valida, 'ORIGEM_POTENCIA'] = 'reconstruida_todayyield'

mask_fallback = df_inv['TOTALACTIVEPOWER'].isna() & df_inv['TOTALDCPOWER'].notna()
df_inv.loc[mask_fallback, 'TOTALACTIVEPOWER'] = (df_inv.loc[mask_fallback, 'TOTALDCPOWER'] * 0.98).clip(0, 125000)
df_inv.loc[mask_fallback, 'ORIGEM_POTENCIA'] = 'imputada_dc'

print("\n=== AUDITORIA DE ORIGEM DA POTÊNCIA ATIVA (FASE 2.5) ===")
print(df_inv['ORIGEM_POTENCIA'].value_counts().to_string())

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
#      o desbalanceamento das classes, fundamentando o uso de RandomUnderSampler na Fase 6.

# 5) baixa_performance (0 ou 1): 1 se pr_intervalo < 0.70; 0 caso contrário
df_valido['baixa_performance'] = np.where(df_valido['pr_intervalo'] < 0.70, 1, 0)
df_merged['baixa_performance'] = np.where(
    (df_merged['SLOPETRANSIENTIRRADIATION'] >= 200) & (df_merged['pr_intervalo'] < 0.70),
    1, 0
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
# Validação cruzada:
# - Método (a): energia diária pelo contador acumulado TODAYYIELD.
# - Método (b): energia diária pela integração da potência ativa em intervalos
#   de 5 minutos.
# - Comparação dos dois métodos com a energia diária oficial do SCADA.
# - Comparação do PR diário calculado com o PLANTPR oficial.
#
# IMPORTANTE:
# Os métodos A e B utilizam df_inv, que contém as leituras dos inversores
# mesmo quando não existe correspondência temporal na estação meteorológica.
# A irradiância diária é calculada separadamente com df_meteo.

# ------------------------------------------------------------------------------
# Preparação das bases independentes
# ------------------------------------------------------------------------------

# Cópia dos dados dos inversores para preservar df_inv original
df_inv_validacao = df_inv.copy()

# Garantir que DEVICETIME esteja no formato datetime
df_inv_validacao['DEVICETIME'] = pd.to_datetime(df_inv_validacao['DEVICETIME'])

# Criar a data de referência para agrupamento diário
df_inv_validacao['DATA'] = (df_inv_validacao['DEVICETIME'].dt.normalize())

# Converter potência ativa de W para kW
df_inv_validacao['potencia_ativa_kw'] = (df_inv_validacao['TOTALACTIVEPOWER'].fillna(0)
.clip(lower=0) / 1000.0)

# ------------------------------------------------------------------------------
# Método (a): Energia diária pelo contador acumulado TODAYYIELD
# ------------------------------------------------------------------------------

# TODAYYIELD é um contador acumulado por inversor, em Wh.
# Utilizamos o valor máximo diário de cada inversor e somamos os inversores.
# A conversão de Wh para kWh é feita dividindo por 1000.

energia_metodo_a = (df_inv_validacao.groupby(['DATA', 'PSKEY'])['TODAYYIELD'].max().groupby('DATA').sum(min_count=1).div(1000.0)
    .reset_index(name='ENERGIA_A_TODAYYIELD_KWH'))

# ------------------------------------------------------------------------------
# Método (b): Energia diária pela integração da potência ativa
# ------------------------------------------------------------------------------

# Energia = Potência (kW) x Tempo (h)
# Considerando intervalos de 5 minutos:
# 5 / 60 = 0,08333 hora.

df_inv_validacao['ENERGIA_INTERVALO_KWH'] = (df_inv_validacao['potencia_ativa_kw'] * (5.0 / 60.0))

# Somar a energia de todos os inversores em cada dia
energia_metodo_b = (df_inv_validacao.groupby('DATA')['ENERGIA_INTERVALO_KWH'].sum()
    .reset_index(name='ENERGIA_B_POTENCIA_KWH'))

# ------------------------------------------------------------------------------
# Potência instalada total da usina
# ------------------------------------------------------------------------------

potencia_total_usina_kwp = mapa_potencia_kwp.sum()

# ------------------------------------------------------------------------------
# Irradiação diária no plano dos módulos (HSP)
# ------------------------------------------------------------------------------

# A irradiância é obtida da estação meteorológica.
# Integração dos valores de irradiância em W/m² ao longo dos intervalos
# de 5 minutos, convertendo o resultado para kWh/m².

df_meteo_validacao = df_meteo.copy()
df_meteo_validacao['DEVICETIME'] = pd.to_datetime(df_meteo_validacao['DEVICETIME'])
df_meteo_validacao['DATA'] = (df_meteo_validacao['DEVICETIME'].dt.normalize())

irrad_diaria_kwh_m2 = (df_meteo_validacao.groupby('DATA')['SLOPETRANSIENTIRRADIATION']
    .apply(lambda s: (s.fillna(0).clip(lower=0) * (5.0 / 60.0)).sum() / 1000.0)
    .reset_index(name='HSP_POA_KWH_M2'))

# ------------------------------------------------------------------------------
# Identificação da coluna oficial de energia diária do SCADA
# ------------------------------------------------------------------------------

# Priorizar a coluna DAILYYIELDOFPLANT, caso esteja disponível.
# Se não estiver, procurar uma coluna de energia/yield compatível.

if 'DAILYYIELDOFPLANT' in df_diario.columns:
    col_energia_scada = 'DAILYYIELDOFPLANT'
else:
    colunas_energia = [c for c in df_diario.columns if ('YIELD' in c or 'ENERGY' in c) and 'TOTAL' not in c]

    if not colunas_energia:
        raise ValueError("Não foi encontrada uma coluna de energia diária no SCADA.")      

    col_energia_scada = colunas_energia[0]

# ------------------------------------------------------------------------------
# Montagem da base de validação
# ------------------------------------------------------------------------------

df_val_scada = (df_diario[['DATA', col_energia_scada, 'PLANTPR']].merge(energia_metodo_a,on='DATA',how='inner')
    .merge(energia_metodo_b, on='DATA', how='inner').merge(irrad_diaria_kwh_m2 ,on='DATA',how='inner'))

# ------------------------------------------------------------------------------
# Conversão de unidades: SCADA Wh -> kWh
# ------------------------------------------------------------------------------

# A coluna DAILYYIELDOFPLANT está em Wh.
# Os métodos A e B estão em kWh.
# Portanto, é obrigatório converter o SCADA antes da comparação.

df_val_scada['ENERGIA_SCADA_KWH'] = (df_val_scada[col_energia_scada] / 1000.0)

# ------------------------------------------------------------------------------
# Cálculo do Performance Ratio diário
# ------------------------------------------------------------------------------

# PR = Energia produzida / (Potência instalada x HSP)
# O resultado é comparado ao PLANTPR informado pelo SCADA.

denominador_pr = (potencia_total_usina_kwp * df_val_scada['HSP_POA_KWH_M2'])

df_val_scada['PR_CALCULADO'] = np.where(denominador_pr > 0, df_val_scada['ENERGIA_B_POTENCIA_KWH'] / denominador_pr,
    np.nan)

# ------------------------------------------------------------------------------
# Diferenças percentuais entre os métodos e o SCADA
# ------------------------------------------------------------------------------

# Evitar divisão por zero na energia oficial do SCADA.
df_val_scada['DIF_A_VS_SCADA_PCT'] = np.where(df_val_scada['ENERGIA_SCADA_KWH'] > 0,
    ((df_val_scada['ENERGIA_A_TODAYYIELD_KWH'] - df_val_scada['ENERGIA_SCADA_KWH'])
     / df_val_scada['ENERGIA_SCADA_KWH']) * 100, np.nan)

df_val_scada['DIF_B_VS_SCADA_PCT'] = np.where(
    df_val_scada['ENERGIA_SCADA_KWH'] > 0,
    ((df_val_scada['ENERGIA_B_POTENCIA_KWH'] - df_val_scada['ENERGIA_SCADA_KWH'])
     / df_val_scada['ENERGIA_SCADA_KWH']) * 100,
    np.nan
)

# Diferença absoluta entre o PR calculado e o PR oficial do SCADA
df_val_scada['DIF_PR_ABS'] = (df_val_scada['PR_CALCULADO'] - df_val_scada['PLANTPR'])

# ------------------------------------------------------------------------------
# Resultados da validação
# ------------------------------------------------------------------------------

print("\n=== 3.4 VALIDAÇÃO CRUZADA CONTRA O SCADA " "(ENERGIA E PR DIÁRIO) ===")
print(f"Potência instalada total estimada da usina: "f"{potencia_total_usina_kwp:.2f} kWp")
print(f"Coluna de energia do SCADA comparada: "f"'{col_energia_scada}'")
print(f"Erro médio absoluto - Método (a) TODAYYIELD vs SCADA: "f"{df_val_scada['DIF_A_VS_SCADA_PCT'].abs().mean():.2f}%")
print(f"Erro médio absoluto - Método (b) Potência*5min vs SCADA: "f"{df_val_scada['DIF_B_VS_SCADA_PCT'].abs().mean():.2f}%")
print(f"Diferença média absoluta - PR Calculado vs PLANTPR (SCADA): "f"{df_val_scada['DIF_PR_ABS'].abs().mean():.4f}")
print("\nAmostra dos 5 primeiros dias da validação SCADA:")
print(df_val_scada[['DATA',col_energia_scada,'ENERGIA_SCADA_KWH','ENERGIA_A_TODAYYIELD_KWH',
            'ENERGIA_B_POTENCIA_KWH','HSP_POA_KWH_M2','PLANTPR','PR_CALCULADO']].head().to_string(index=False))

# ------------------------------------------------------------------------------
# Verificações de consistência
# ------------------------------------------------------------------------------

assert not df_val_scada.empty, ("A validação SCADA não gerou registros. "
    "Verifique as datas e os merges.")
assert (df_val_scada['ENERGIA_SCADA_KWH'] >= 0).all(), "Foram encontrados valores negativos na energia SCADA."
print(f"\nDias utilizados na validação: {len(df_val_scada)}")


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

## 4.1.1 DISCUSSÃO DE CORRELAÇÃO x CAUSALIDADE

# Existe forte correlação positiva entre irradiância solar (TRANSIENTHORIZONTALIRRADIATION),
# temperatura do módulo (TEMPERATUREMODULE) e potência ativa gerada. Porém, correlação não
# implica causalidade direta em todos os cenários:
# 1. Variável de confusão (terceira variável): a temperatura do módulo correlaciona-se
#    positivamente com a potência porque ambas são impulsionadas pela irradiância solar ao
#    longo do dia — na física fotovoltaica, calor excessivo reduz a eficiência (coeficiente
#    térmico negativo).
# 2. Coincidência temporal vs. causa raiz: a queda do inversor 1_7_3 antes de 20/10 e do
#    1_4_2 a partir de 12/10 poderiam parecer efeito climático no dado agregado, mas as
#    causas reais são sujidade (sanada em 20/10) e degradação pontual (iniciada em 12/10).
#    Já os cortes de 11/10 e 25/10 ocorrem sob alta irradiância por curtailment de rede.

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

# --- Diagnóstico dos Inversores com Baixa Performance e Eventos da Usina ---
# - Curtailment (11/10 e 25/10): cortes simultâneos sob alta irradiância (restrição de rede).
# - 2093517_1_2_1: queda recorrente nas manhãs por baixa resistência de isolamento (< 20 kOhm).
# - 2093517_1_4_2: operou normal no início do mês; degradação/falha iniciada em 12/10.
# - 2093517_1_7_3: sujidade acumulada, com recuperação imediata após limpeza em 20/10.
# - 2093517_1_9_3: baixa performance sem relação com a temperatura (causa elétrica/string).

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


# Filtrando apenas o inversor 1_9_3 e momentos de alta irradiância (onde a falha importa)

df_inv = df_sol[(df_sol["PSKEY"] == "2093517_1_9_3") & (df_sol["SLOPETRANSIENTIRRADIATION"] > 200)].copy()

df_inv["Status"] = df_inv["baixa_performance"].map({0: "Normal", 1: "Crítico (Falha)"})

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df_inv,
    x="TEMPPVMODULE",
    y="potencia_ativa_kw",
    hue="Status",
    palette={"Normal": "#1f77b4", "Crítico (Falha)": "#d62728"},
    alpha=0.5,
    s=25
)

plt.title("Inversor 1_9_3: Temperatura do Módulo vs. Potência Ativa")
plt.xlabel("Temperatura do Módulo (°C)")
plt.ylabel("Potência Ativa (kW)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("fase4_evidencia_temperatura_1_9_3.png", dpi=150, bbox_inches="tight")
#plt.show()

#-----------------------------------------------------------------------------------------
# ## 4.6 Diagnóstico de falhas de isolamento (< 20 kΩ) por inversor
#-----------------------------------------------------------------------------------------

falhas_isolamento = df_integrado[df_integrado['ARRAYINSULATIONRESISTANCE'] < 20].copy()

resumo_isolamento = falhas_isolamento.groupby('PSKEY').agg(
    ocorrencias=('ARRAYINSULATIONRESISTANCE', 'count'),
    min_kohm=('ARRAYINSULATIONRESISTANCE', 'min'),
    media_kohm=('ARRAYINSULATIONRESISTANCE', 'mean'),
    potencia_media_w=('TOTALACTIVEPOWER', 'mean'),
    primeiro_registro=('DEVICETIME', 'min'),
    ultimo_registro=('DEVICETIME', 'max')
).sort_values('ocorrencias', ascending=False)

print("=== INVERSORES COM RESISTÊNCIA DE ISOLAMENTO < 20 kΩ ===")
print(resumo_isolamento.round(2).to_string())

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

# 5.1 Filtro estrito: intervalos diurnos (>= 200 W/m²) saudáveis (baixa_performance == 0) e 
#     separando o clima e potencia ativa em treino e teste (80/20) para regressão.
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

linhas_regressao = [
    medir_regressor('baseline (media)', DummyRegressor(strategy='mean'))
]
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
# * Base diurna completa (df_sol, irradiância >= 200 W/m²): Uso de todos os intervalos
#   diurnos (normais 0 e anômalos 1) para distinguir ambas as classes em operação solar.
# * Proteção contra vazamento de dados (colunas_proibidas): Exclusão explícita de
#   potencia_ativa_kw, pr_intervalo e TOTALDCPOWER, pois carregam ou calculam
#   diretamente o alvo (pr_intervalo < 0,70). Mantém-se clima, hora, potência nominal
#   e telemetria auxiliar do inversor (MPPT1VOLTAGE, INTERNALAIRTEMPERATURE).
# * Codificação categórica (OneHotEncoder): Conversão do identificador do inversor
#   (PSKEY) em colunas binárias (INV_*) sem ordem numérica artificial.
# * Divisão estratificada (test_size=0.20, stratify=y_clf) e balanceamento restrito
#   ao treino: Subamostragem aleatória (RandomUnderSampler) aplicada somente em
#   X_treino e y_treino; métricas de treino avaliadas sobre os dados originais
#   (antes do balanceamento) e teste mantido 100% intacto.
# * Escalonamento seletivo (ColumnTransformer): Padronização (StandardScaler) aplicada
#   apenas às variáveis contínuas no pipeline do KNN, mantendo as colunas binárias
#   (INV_*) intactas em 0 e 1, enquanto a Árvore de Decisão opera sem escalonamento.
# * Visualização da arvore de decisão (DecisionTreeClassifier) com `max_depth=8`(Campeã)

## ## 6.1 Preparação das Features e Divisão Estratificada
#
# * **Variáveis contínuas (`colunas_continuas`):** Leituras climáticas, térmicas,
#   elétricas (`MPPT1VOLTAGE`), hora decimal e potência instalada.
# * **Variável categórica (`colunas_categoricas`):** Identificador do inversor
#   (`PSKEY`) mantido em formato original até o split (sem `fit` pré-divisão),
#   sendo codificado exclusivamente no treino dentro do pipeline da etapa 6.3.
# * **Separação 80/20 estratificada (`stratify=y`):** Mantém o conjunto de teste
#   100% intacto com a proporção real da usina (~8,23% de baixa performance).
colunas_continuas = [
    'SLOPETRANSIENTIRRADIATION', 'TRANSIENTHORIZONTALIRRADIATION',
    'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED',
    'INTERNALAIRTEMPERATURE', 'MPPT1VOLTAGE',
    'hora_decimal', 'potencia_instalada_kwp'
]
colunas_categoricas = ['PSKEY']

# Sem qualquer .fit() antes do split — elimina vazamento de categorias pré-divisão
X_clf = df_sol[colunas_continuas + colunas_categoricas].reset_index(drop=True)
y_clf = df_sol['baixa_performance'].reset_index(drop=True)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X_clf, y_clf, test_size=0.20, stratify=y_clf, random_state=42
)

# ## 6.2 Balanceamento Exclusivamente no Treino (`RandomUnderSampler`)
#
# * **Subamostragem aleatória (`RandomUnderSampler`):** Aplicada estritamente em
#   `X_treino` e `y_treino` para equilibrar as classes em 50%/50% sem criar
#   registros sintéticos intermediários nas colunas binárias de inversores e
#   sem qualquer vazamento para `X_teste`.

rus = RandomUnderSampler(random_state=42)
X_treino_bal, y_treino_bal = rus.fit_resample(X_treino, y_treino)

print(f"\nProporção classe 1 no teste (intacto): {y_teste.mean()*100:.2f}%")
print(f"Proporção classe 1 no treino balanceado (RUS): {y_treino_bal.mean()*100:.2f}% ({len(y_treino_bal)} amostras)")

# ## 6.3 Pré-processamento Encapsulado (`ColumnTransformer`) e Otimização
#
# * **Codificação e escalonamento exclusivamente no treino (`ColumnTransformer`):**
#   Aplica `OneHotEncoder` em `PSKEY` e `StandardScaler` apenas em `colunas_continuas`
#   (no KNN), ajustados somente dentro dos pipelines após o split para evitar
#   qualquer vazamento de categorias ou escalas.
# * **Árvore sem escalonamento:** Mantém as contínuas em escala física original
#   (`passthrough`) e codifica `PSKEY` via `OneHotEncoder` dentro do pipeline.
# * **Diagnóstico de overfitting:** Avaliação simultânea no treino original
#   (`X_treino`) e no teste intacto (`X_teste`) variando `max_depth` e `n_neighbors`.

preprocessador_knn = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), colunas_continuas),
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), colunas_categoricas)
    ])
preprocessador_arvore = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', colunas_continuas),
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), colunas_categoricas)
    ])

linhas_curva_clf = []

for prof in [2, 4, 6, 8, 12, None]:
    clf_arv = make_pipeline(preprocessador_arvore, DecisionTreeClassifier(max_depth=prof, random_state=42))
    clf_arv.fit(X_treino_bal, y_treino_bal)
    pred_tr = clf_arv.predict(X_treino)
    pred_te = clf_arv.predict(X_teste)
    linhas_curva_clf.append({
        'modelo': 'arvore',
        'parametro': f'max_depth={prof}',
        'precisao_treino': precision_score(y_treino, pred_tr, zero_division=0),
        'recall_treino': recall_score(y_treino, pred_tr, zero_division=0),
        'f1_treino': f1_score(y_treino, pred_tr, zero_division=0),
        'precisao_teste': precision_score(y_teste, pred_te, zero_division=0),
        'recall_teste': recall_score(y_teste, pred_te, zero_division=0),
        'f1_teste': f1_score(y_teste, pred_te, zero_division=0),
        'diferenca_overfit': f1_score(y_treino, pred_tr, zero_division=0) - f1_score(y_teste, pred_te, zero_division=0)
    })

for k in [1, 3, 5, 9, 15, 31]:
    clf_knn = make_pipeline(preprocessador_knn, KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
    clf_knn.fit(X_treino_bal, y_treino_bal)
    pred_tr = clf_knn.predict(X_treino)
    pred_te = clf_knn.predict(X_teste)
    linhas_curva_clf.append({
        'modelo': 'knn',
        'parametro': f'n_neighbors={k}',
        'precisao_treino': precision_score(y_treino, pred_tr, zero_division=0),
        'recall_treino': recall_score(y_treino, pred_tr, zero_division=0),
        'f1_treino': f1_score(y_treino, pred_tr, zero_division=0),
        'precisao_teste': precision_score(y_teste, pred_te, zero_division=0),
        'recall_teste': recall_score(y_teste, pred_te, zero_division=0),
        'f1_teste': f1_score(y_teste, pred_te, zero_division=0),
        'diferenca_overfit': f1_score(y_treino, pred_tr, zero_division=0) - f1_score(y_teste, pred_te, zero_division=0)
    })

df_curva_clf = pd.DataFrame(linhas_curva_clf)
print("\nCurva de Otimização Treino (Original) vs. Teste (Classe 1):")
print(df_curva_clf.round(2).to_string(index=False))

# ## 6.3.1 Análise de Overfitting e Justificativa da Escolha

#A comparação entre os resultados de treino e teste demonstra que a Árvore de Decisão
#apresenta comportamento relativamente estável nas profundidades avaliadas.
#Nas profundidades 2, 4, 6 e 8, o F1-score permanece praticamente constante, variando 
#entre 0,80 e 0,82 no treino e entre 0,80 e 0,82 no teste. Isso indica que o aumento da 
#complexidade até `max_depth=8` não provoca uma diferença relevante entre os conjuntos.
#A partir de `max_depth=12`, observa-se um pequeno aumento da diferença entre treino e 
#teste, com F1 de 0,84 no treino e 0,83 no teste. Na árvore sem limite de profundidade 
#(`max_depth=None`), essa diferença aumenta para 0,01, com F1 de 0,85 no treino e 0,84 
#no teste. Esses resultados indicam uma tendência inicial de sobreajuste, embora sem 
#evidência de overfitting acentuado.
#A configuração `max_depth=8` foi escolhida como compromisso entre desempenho e 
#simplicidade. Embora profundidades maiores apresentem F1 ligeiramente superior no 
#teste, o ganho é pequeno: apenas 0,01 em relação à profundidade 8 para `max_depth=12` 
#e 0,02 para `max_depth=None`.
#Assim, a profundidade 8 oferece desempenho competitivo, recall de 0,99 e menor 
#complexidade estrutural, favorecendo a interpretabilidade das regras e sua utilização pela 
#equipe de operação e manutenção.
#No KNN, observa-se uma pequena diferença entre treino e teste em K=1 (F1 de 0,80 no treino 
#e 0,78 no teste), indicando uma possível tendência de sobreajuste, embora não acentuada. 
#O valor K=3 apresenta o maior F1-score de teste (0,79), enquanto K=5 alcança 0,77, 
#mantendo recall de 0,99. Optou-se por K=5 como um compromisso entre desempenho e 
#estabilidade da classificação, considerando que um número maior de vizinhos tende a 
#reduzir a sensibilidade a ruídos locais.

# ## 6.4 Comparação Final dos Modelos Candidatos no Conjunto de Teste
#
# * **Modelos avaliados:** `DummyClassifier (most_frequent)` como piso de
#   referência, `KNN (K=5)` com `ColumnTransformer` e `Árvore (max_depth=8)`.



baseline_clf = DummyClassifier(strategy='most_frequent', random_state=42)
baseline_clf.fit(X_treino_bal, y_treino_bal)

knn_final = make_pipeline(preprocessador_knn, KNeighborsClassifier(n_neighbors=5, n_jobs=-1))
knn_final.fit(X_treino_bal, y_treino_bal)

arvore_final = make_pipeline(preprocessador_arvore, DecisionTreeClassifier(max_depth=8, random_state=42))
arvore_final.fit(X_treino_bal, y_treino_bal)

candidatos_clf = [
    ('Baseline (Most Frequent)', baseline_clf),
    ('KNN (K=5, Padronizado)', knn_final),
    ('Árvore (max_depth=8)', arvore_final)
]

resumo_clf = []
for nome_mod, mod in candidatos_clf:
    y_pred = mod.predict(X_teste)
    vn, fp, fn, vp = confusion_matrix(y_teste, y_pred).ravel()
    resumo_clf.append({
        'modelo': nome_mod,
        'acuracia': accuracy_score(y_teste, y_pred),
        'precisao_1': precision_score(y_teste, y_pred, zero_division=0),
        'recall_1': recall_score(y_teste, y_pred, zero_division=0),
        'f1_teste': f1_score(y_teste, y_pred, zero_division=0),
        'VN': vn,
        'FP (alarmes_falsos)': fp,
        'FN (falhas_perdidas)': fn,
        'VP': vp
    })

df_resumo_clf = pd.DataFrame(resumo_clf)
print("\nQuadro Comparativo Final dos Classificadores (Teste):")
print(df_resumo_clf.round(2).to_string(index=False))

# Aliases para compatibilidade com os relatórios, gráficos e Fase 7 abaixo
rotulos_treino = y_treino
rotulos_teste = y_teste
atributos_treino = X_treino
atributos_teste = X_teste

modelo_baseline_clf = baseline_clf
modelo_knn_clf = knn_final
modelo_arvore_clf = arvore_final

previsoes_baseline = baseline_clf.predict(X_teste)
previsoes_knn = knn_final.predict(X_teste)
previsoes_arvore = arvore_final.predict(X_teste)
tabela_final_classificacao = df_resumo_clf.copy()

# 6.5 Matrizes de Confusão dos Modelos Finalistas (Conjunto de Teste)
figura, eixos = plt.subplots(1, 2, figsize=(12, 4.8))
for eixo, (titulo, predicoes) in zip(
    eixos,
    [('KNN (K=5, Padronizado)', previsoes_knn), ('Árvore (max_depth=8)', previsoes_arvore)]
):
    ConfusionMatrixDisplay.from_predictions(
        rotulos_teste, predicoes,
        display_labels=['Normal (0)', 'Baixa Perf (1)'],
        cmap='Blues', colorbar=False, ax=eixo
    )
    eixo.set_title(titulo)
    eixo.set_xlabel('Previsto')
    eixo.set_ylabel('Real')

figura.tight_layout()
figura.savefig('fase6_matrizes_confusao.png', dpi=150, bbox_inches='tight')
#plt.show()

# Árvore de Decisão campeã (max_depth=8) sem escalonamento para manter as unidades físicas reais
X_treino_arvore = preprocessador_arvore.fit_transform(X_treino)
nomes_features_arvore = preprocessador_arvore.get_feature_names_out()

modelo_arvore_campeao = DecisionTreeClassifier(max_depth=8, random_state=42).fit(X_treino_arvore, y_treino)
print(export_text(modelo_arvore_campeao, feature_names=list(nomes_features_arvore)))

# Plota os 3 primeiros níveis da árvore de profundidade 8 para visualização clara na apresentação
figura, eixo = plt.subplots(figsize=(18, 8))
plot_tree(
    modelo_arvore_campeao,
    max_depth=3,
    feature_names=list(nomes_features_arvore),
    class_names=["normal", "baixa_performance"],
    filled=True,
    rounded=True,
    fontsize=9,
    ax=eixo
)
figura.tight_layout()
plt.savefig("fase6_arvore_decisao.png", dpi=150)
#plt.close()

# ==============================================================================
# FASE 7: AVALIAÇÃO DE NEGÓCIO — CUSTOS ASSIMÉTRICOS E VEREDITO FINAL
# ==============================================================================
# * Classification Report completo dos finalistas (KNN e Árvore) no conjunto de teste.
# * Premissa oficial do projeto: Custo de triagem de um Falso Positivo = R$ 0,60 por
#   intervalo alertado à toa; Custo de um Falso Negativo = custo_medio_fn (estimado
#   pelo modelo de regressão na Fase 5 × R$ 0,50/kWh).
# * Análise de sensibilidade (R$ 0,30, R$ 0,60 e R$ 1,20) e gráfico de composição de
#   custos (fase7_custo_operacional.png) para fundamentar a decisão de implantação.

# 7.1 Classification Report completo para os dois melhores classificadores
print("\n=== CLASSIFICATION REPORT — KNN (K=5, Padronizado) ===")
print(classification_report(rotulos_teste, previsoes_knn, target_names=['Normal (0)', 'Baixa Perf (1)']))

print("=== CLASSIFICATION REPORT — ÁRVORE DE DECISÃO (max_depth=8) ===")
print(classification_report(rotulos_teste, previsoes_arvore, target_names=['Normal (0)', 'Baixa Perf (1)']))

# 7.2 Cálculo do custo operacional no teste (premissa oficial: FP = R$ 0,60)
custo_fp_base = 0.60

quadro_negocio = tabela_final_classificacao[[
    'modelo', 'precisao_1', 'recall_1', 'f1_teste', 'FP (alarmes_falsos)', 'FN (falhas_perdidas)'
]].copy()

quadro_negocio['custo_fp_reais'] = quadro_negocio['FP (alarmes_falsos)'] * custo_fp_base
quadro_negocio['custo_fn_reais'] = quadro_negocio['FN (falhas_perdidas)'] * custo_medio_fn
quadro_negocio['custo_total_reais'] = quadro_negocio['custo_fp_reais'] + quadro_negocio['custo_fn_reais']

custo_baseline = quadro_negocio.loc[
    quadro_negocio['modelo'] == 'Baseline (Most Frequent)', 'custo_total_reais'
].values[0]
quadro_negocio['economia_vs_baseline_reais'] = custo_baseline - quadro_negocio['custo_total_reais']

print(f"\nAvaliação Financeira no Conjunto de Teste (Custo FP = R$ {custo_fp_base:.2f} | Custo FN = R$ {custo_medio_fn:.2f}):")
print(quadro_negocio.round(2).to_string(index=False))

# 7.3 Análise de sensibilidade para diferentes custos de triagem de alarme falso (custo_fp)
linhas_sensibilidade = []
for custo_fp in [0.30, 0.60, 1.20]:
    for _, linha in tabela_final_classificacao.iterrows():
        custo_tot = linha['FP (alarmes_falsos)'] * custo_fp + linha['FN (falhas_perdidas)'] * custo_medio_fn
        linhas_sensibilidade.append({
            'custo_fp_unitario': f'R$ {custo_fp:.2f}',
            'modelo': linha['modelo'],
            'custo_total_teste': custo_tot
        })

tabela_sensibilidade = pd.DataFrame(linhas_sensibilidade).pivot(
    index='modelo', columns='custo_fp_unitario', values='custo_total_teste'
)
print("\nAnálise de Sensibilidade — Custo Total no Teste por Custo Unitário de Alarme Falso (FP):")
print(tabela_sensibilidade.round(2).to_string())

# 7.4 Gráfico comparativo de composição de custos (FP vs. FN)
figura, eixo = plt.subplots(figsize=(9, 4.8))
modelos_nomes = quadro_negocio['modelo']
x_pos = np.arange(len(modelos_nomes))

barras_fp = eixo.bar(x_pos, quadro_negocio['custo_fp_reais'], width=0.5, label='Custo Alarmes Falsos (FP)', color='#6c757d')
barras_fn = eixo.bar(
    x_pos, quadro_negocio['custo_fn_reais'], width=0.5,
    bottom=quadro_negocio['custo_fp_reais'], label='Custo Falhas Perdidas (FN)', color='#d9534f'
)

for idx, total in enumerate(quadro_negocio['custo_total_reais']):
    eixo.text(idx, total + 25, f'Total: R$ {total:,.2f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

eixo.set_xticks(x_pos)
eixo.set_xticklabels(modelos_nomes)
eixo.set_ylabel('Custo Total no Conjunto de Teste (R$)')
eixo.set_title('Composição de Custos Operacionais: Alarmes Falsos (FP) vs. Falhas Perdidas (FN)')
eixo.set_ylim(0, quadro_negocio['custo_total_reais'].max() * 1.18)
eixo.legend(frameon=False)
eixo.grid(axis='y', alpha=0.25)
eixo.spines[['top', 'right']].set_visible(False)

figura.tight_layout()
figura.savefig('fase7_custo_operacional.png', dpi=150)
#plt.show()