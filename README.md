<div align="center">

# 🌱 Agrobot — Robô Agrícola Autônomo & Edge AI

**Simulador autônomo ponta a ponta: da visão aérea de drone à decisão embarcada em tempo real**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)](https://matplotlib.org/)
[![Pillow](https://img.shields.io/badge/Pillow-Pillow-yellow?style=for-the-badge&logo=python&logoColor=white)](https://python-pillow.org/)

*Projeto concebido no Instituto de Ciências Exatas e Tecnológicas da Universidade Federal de Jataí (UFJ).*

</div>

---

## 🎯 O que é este projeto?

Na agricultura moderna, pulverizar veneno em uma plantação inteira causa desperdício financeiro e danos ambientais severos. A solução ideal é a **pulverização seletiva (*Spot Spraying*)**: o robô vai apenas onde há infestação e aplica o defensivo cirurgicamente.

Este projeto é um **simulador autônomo completo** em Python. Ele resolve o problema desde a escala macro até a micro:
1. **Macro:** Recebe uma foto aérea da fazenda tirada por drone/satélite e a converte em um mapa navegável.
2. **Navegação Inteligente:** Traça a rota ideal evitando amassar a plantação e contornando lagos e pedras.
3. **Segurança Reativa:** Se uma caminhonete ou obstáculo imprevisto bloquear a pista, ele freia e replaneja a rota sozinho via ultrassom (*Raycasting*).
4. **Micro (Edge AI):** Ao chegar na planta suspeita, o robô liga a câmera e usa **Machine Learning (Random Forest)** localmente para confirmar se é praga ou cultura saudável antes de abrir os bicos de pulverização.
5. **Física da Energia:** Modela o consumo de bateria atrelado ao peso do tanque (à medida que pulveriza, o robô fica mais leve e consome menos energia).

---

## 🔄 Fluxo Completo de Execução

O diagrama abaixo ilustra como a informação transita desde o processamento da imagem aérea até a tomada de decisão em campo:

```mermaid
flowchart TD
    subgraph S0["0. Visão Computacional (Foto -> Matriz)"]
        FOTO[Imagem da Lavoura: PNG/JPG] --> SEG[Segmentação HSV: Estrada, Praga, Pedra/Lago]
        SEG --> GRID[Grid Map Discretizado N x N]
        GRID --> GARAGEM[BFS: Escolha Automática da Garagem]
    end

    subgraph S1["1. Planejamento Deliberativo"]
        GARAGEM --> COBERTURA[Planejar Paradas da Barra 3x3]
        COBERTURA --> PREVOO{Bateria cobre\nIda + Pulv + Volta?}
        PREVOO -- Não --> ABORTA[Falha Crítica / Abortar Missão]
        PREVOO -- Sim --> ROTA_A[A*: Rota com Custo de Terreno]
    end

    subgraph S2["2. Navegação & Camada Reativa"]
        ROTA_A --> ANDAR[Avançar 1 célula por tick]
        ANDAR --> RAYCAST{Ultrassom Raycast:\nObstáculo surpresa?}
        RAYCAST -- Sim --> FREIO[Reflexo: Freio Imediato & Replanejamento A*]
        FREIO --> ANDAR
        RAYCAST -- Não --> ODOM[Atualiza Odometria + Drift + GPS]
        ODOM --> CHEGOU{Chegou na parada?}
        CHEGOU -- Não --> ANDAR
        CHEGOU -- Sim --> ANALISE[Estado: AnalisandoPlanta]
    end

    subgraph S3["3. Edge AI & Spot Spraying"]
        ANALISE --> ML_PRED[Random Forest: Inferência Óptica Local]
        ML_PRED --> CONF{Confiança >= 70% & Praga?}
        CONF -- Sim --> PULV[Pulverizando: Esvazia Tanque & Alivia Peso]
        CONF -- Não / Saudável --> PRESERV[Preservar: Economiza Insumo Químico]
        PULV --> PROX_PARADA{Há mais paradas?}
        PRESERV --> PROX_PARADA
        PROX_PARADA -- Sim --> ROTA_A
        PROX_PARADA -- Não --> RETORNO[RetornandoBase: Tanque Leve]
    end

    subgraph S4["4. Encerramento & Exportação"]
        RETORNO --> CONCLUIDO[Concluído na Garagem]
        CONCLUIDO --> EXPORT[Salva missao_robo.gif + odometria_vs_real.png]
    end
```

---

## 🏛️ Os 4 Pilares da Arquitetura

O código foi arquitetado com isolamento estrito de responsabilidades para simular um sistema robótico real:

| Pilar | Módulo / Tecnologia | O que faz no sistema |
| :--- | :--- | :--- |
| **1. Cérebro Preditivo** | `RandomForestClassifier` (Scikit-Learn) | Analisa três variáveis biométricas da planta: **Intensidade do Canal Verde**, **Área Foliar ($cm^2$)** e **Altura ($cm$)**. Se a confiança matemática for $> 70\%$, confirma praga; caso contrário, adota o princípio da precaução e poupa o produto químico. |
| **2. O Maestro (FSM)** | Padrão *State* (`abc`, POO) | Gerencia a missão sem condicionais gigantes: `VerificandoMissao` $\rightarrow$ `IndoParaAlvo` $\rightarrow$ `AnalisandoPlanta` $\rightarrow$ `Pulverizando` $\rightarrow$ `RetornandoBase` $\rightarrow$ `Concluido`. |
| **3. O Chassi & Física** | Modelagem Dinâmica | O consumo da bateria depende da tração e do peso: $30\,\text{kg}$ (chassi) $+ 20\,\text{kg}$ (calda cheia) $= 50\,\text{kg}$. A volta após a pulverização é significativamente mais econômica porque o tanque está vazio. |
| **4. Visão & Simulação** | Processamento Digital & Matplotlib | Segmentação matricial por cor, animação com painel triplo em tempo real e exportação dos resultados em GIF e PNG. |

---

## 🗺️ Como a Imagem Vira um Mapa de Navegação?

O software carrega a foto aérea da lavoura e analisa a matriz de pixels no espaço de cor **HSV**, categorizando o terreno em células discretas:

| Cor na Foto | Categoria | Célula | Comportamento no Algoritmo de Rota (A\*) |
| :--- | :--- | :---: | :--- |
| **Bege Claro** | Estrada / Trilha | `0` | **Custo 1 (Preferencial):** Pista rápida, permite aceleração máxima em linha reta. |
| **Cinza / Azul Escuro** | Pedras, Lagos, Muros | `1` | **Intransponível (Infinito):** O robô contorna obrigatoriamente. |
| **Verde** | Lavoura Sadia | `2` | **Custo 3 (Penalidade):** Pode ser atravessada se necessário, mas o robô evita para não compactar solo nem danificar a plantação. |
| **Vermelho / Laranja** | Foco de Infestação | `3` | **Alvo:** Ponto crítico que define os clusters de pulverização. |
| **Azul Claro (Simulado)** | Área Pulverizada | `4` | Registro visual de que a barra cobriu o setor com sucesso. |

---

## 🖥️ O Painel de Visualização Triplo

Durante a simulação, o sistema renderiza uma janela interativa dividida em três partes integradas:

```
┌─────────────────────────┬─────────────────────────┬─────────────────────────┐
│     1. MUNDO FÍSICO     │   2. VISÃO DA MÁQUINA   │      3. TELEMETRIA      │
│  Foto aérea original,   │  Grid numérico [y][x]   │ Bateria em tempo real,  │
│  marcação dos alvos e   │  com custos de terreno, │ peso do tanque, log de  │
│  obstáculos imprevistos │  rotas A* calculadas    │ eventos e odometria     │
│ (ex: caminhonete real)  │  e posição do robô [R]  │ (deriva vs correção GPS)│
└─────────────────────────┴─────────────────────────┴─────────────────────────┘
```

---

## 🚀 Como Executar o Projeto

### 1. Clonar o repositório e preparar o ambiente

```bash
# Clone o repositório
git clone https://github.com/rodolfozion1719/Robo_Agricola-EdgeAI.git
cd Robo_Agricola-EdgeAI

# (Recomendado) Crie e ative um ambiente virtual
python -m venv venv

# No Windows:
venv\Scripts\activate
# No Linux/Mac:
source venv/bin/activate

# Instale as dependências
pip install -r requirements.txt
```

### 2. Rodando com uma imagem de lavoura

Você pode passar qualquer foto de lavoura (como a `lavoura_2.png` incluída no projeto):

```bash
python robo_agricola.py lavoura_2.png
```

O sistema fará a leitura da imagem, detectará a mancha de praga, escolherá a garagem ideal via BFS, calculará as rotas e iniciará a navegação. Ao final, salvará automaticamente:
* **`missao_robo.gif`**: Animação completa de todos os passos da missão.
* **`odometria_vs_real.png`**: Gráfico comparando a posição estimada (*odometria*) com a real e as correções via satélite (GPS).

### 3. Rodando no modo padrão (sem imagem externa)

Se executar diretamente sem parâmetros:
```bash
python robo_agricola.py
```
O robô usará a fazenda padrão sintetizada proceduralmente em resolução $10 \times 10$.

### 4. Executando no Google Colab

Basta abrir o arquivo `robo_agricola.py` em uma célula do Google Colab e executar:
1. Uma janela de upload interativa abrirá automaticamente: **"Escolher arquivos"**.
2. Selecione a imagem da fazenda (`lavoura_2.png`).
3. O simulador atualizará os frames visualmente direto na interface do Colab.

### 5. Executando os testes automatizados

Para verificar a integridade dos sensores de raycasting, o classificador ML, a odometria e o sistema de segurança de bateria:

```bash
python robo_agricola.py --testes
```

---

## 📂 Estrutura do Repositório

```text
Robo_Agricola-EdgeAI/
├── robo_agricola.py         # Código-fonte principal com simulação, FSM, ML e testes
├── lavoura_2.png            # Imagem aérea de exemplo para teste do simulador
├── requirements.txt         # Bibliotecas necessárias (numpy, pandas, sklearn, pillow, etc.)
├── .gitignore               # Ignora artefatos temporários, ambientes virtuais e caches
└── README.md                # Documentação técnica do projeto
```

---

<div align="center">
  <sub>Desenvolvido como projeto de simulação de sistemas inteligentes autônomos aplicados ao agronegócio.</sub>
</div>
