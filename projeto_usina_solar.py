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

# Configuração de parâmetros para visualização completo do describe
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:,.2f}'.format)

# Configuração de parâmetros para visualização
plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid')

# Definição de constantes (Constante par qualquer sorteio aleatório de dados, garantindo reprodutibilidade)
RANDOM_STATE = 42

# FASE 1: CARGA E ANÁLISE EXPLORATÓRIA (EDA)


# 1.1 Carga Inicial SEM Tratamento (Para diagnosticar falhas estruturais dos CSVs)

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

# ------------------------------------------------------------------------------
# 1.2 Carga Corrigida (Aplicando na_values e skipfooter)
# ------------------------------------------------------------------------------
na_tokens = [' ', '']

df_diario_raw = pd.read_csv('usina_diario_out2026.csv', na_values=na_tokens)
df_meteo_raw = pd.read_csv('estacao_meteorologica_5min_out2026.csv', na_values=na_tokens,
    skipfooter=1, engine='python')
df_inv_raw = pd.read_csv('inversores_5min_out2026.csv', na_values=na_tokens)
print("\n=== CONFIRMAÇÃO APÓS CARGA CORRIGIDA ===")
print("\n=== CONFIRMAÇÃO APÓS CARGA CORRIGIDA ===")
print("Última linha de df_meteo_raw agora (sem o rodapé):", df_meteo_raw[['PSKEY', 'DEVICETIME', 'SLOPETRANSIENTIRRADIATION']].tail(1).to_dict('records'))
print("Células com espaço em branco (' ') restantes em Inversores:", (df_inv_raw == ' ').sum().sum())

# ------------------------------------------------------------------------------
# 1.3 Análise Descritiva e Evidências de Códigos de Erro nos Dados Originais
# ------------------------------------------------------------------------------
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
plt.show()

# 1.5 Visualizações Exploratórias Complementares (Diagnóstico de Operação)
# ------------------------------------------------------------------------------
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
plt.show()