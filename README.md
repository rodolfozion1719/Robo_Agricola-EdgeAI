<div align="center">

# 🌱 Agrobot — Robô Agrícola Autônomo & Edge AI

**Simulador de percepção por visão aérea (Drone/Satélite), navegação híbrida, cobertura de pulverização e inferência embarcada (Edge AI)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)](https://matplotlib.org/)
[![Pillow](https://img.shields.io/badge/Pillow-Pillow-yellow?style=for-the-badge&logo=python&logoColor=white)](https://python-pillow.org/)

*Projeto desenvolvido no Instituto de Ciências Exatas e Tecnológicas — **Universidade Federal de Jataí (UFJ)***

</div>

---

## 📌 Visão Geral da Versão Final

Nesta versão, o robô **não depende mais de uma matriz digitada manualmente**: ele recebe uma **imagem aérea/drone da lavoura** (ex: `lavoura_2.png`), realiza segmentação por cores no espaço **HSV** e discretiza a fazenda em um Grid Map numérico. A partir disso:
1. Localiza automaticamente a melhor posição para a **Garagem/Base** através de busca em largura (**BFS**).
2. Agrupa manchas de praga vermelhas/laranjas e calcula a **cobertura ótima de paradas** para a barra de pulverização ($3 \times 3$ células).
3. Navega com **A\*** ponderado por terreno (estrada = custo 1, plantio = custo 3 para não amassar a cultura).
4. Usa **Raycasting Ultrassônico** para detectar obstáculos que não estavam na foto (ex: caminhonetes ou máquinas na pista) e replaneja a rota em tempo real.
5. Executa **Spot Spraying (Edge AI)**: classifica as amostras via `RandomForest` localmente antes de borrifar o defensivo.
6. Renderiza um **painel visual triplo** (Mundo Físico / Visão da Máquina / Telemetria) e salva a animação completa em **`missao_robo.gif`**.

---

## 🏛️ Os 4 Pilares Arquiteturais (Visão do Sistema)

```
┌───────────────────────────────────────────────────────────────────────────┐
│                        ARQUITETURA DO AGROBOT                             │
├─────────────────────┬─────────────────────────────────────────────────────┤
│ 1. Dados & ML       │ • RandomForestClassifier treinado localmente        │
│    (Cérebro)        │ • Features: Canal Verde, Área Foliar, Altura        │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ 2. Máquina Estados  │ • Padrão State (OOP / Polimorfismo)                 │
│    (O Maestro)      │ • Transições: Verificação -> Deslocamento ->        │
│                     │   Análise -> Pulverização -> Retorno Base           │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ 3. Contexto & Física│ • Termodinâmica da Bateria: consumo proporcional    │
│    (O Chassi)       │   à massa líquida do tanque (30kg a 50kg)           │
│                     │ • Aceleração em retas e odometria com correção GPS  │
├─────────────────────┼─────────────────────────────────────────────────────┤
│ 4. Visão & Simulação│ • Segmentação HSV da foto da lavoura em matriz      │
│    (O Monitor)      │ • Dashboard triplo Matplotlib em tempo real + GIF   │
└─────────────────────┴─────────────────────────────────────────────────────┘
```

---

## 🔄 Fluxo de Decisão e Ciclo de Vida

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

## 🎨 Segmentação da Foto (Mundo Real vs Matriz)

| Cor na Foto | Classe Identificada | Valor na Matriz | Comportamento no A\* / Operação |
| :--- | :--- | :---: | :--- |
| **Bege Claro** | Estrada / Acesso Livre | `0` | Custo 1 (Pista rápida, menor atrito e maior velocidade). |
| **Cinza Escuro / Azul** | Pedras, Muros, Lagoa | `1` | **Intransponível** (o robô contorna obrigatoriamente). |
| **Verde** | Lavoura / Plantação Sadia | `2` | Custo 3 (Penalidade alta para evitar amassar a cultura). |
| **Vermelho / Laranja** | Foco de Daninha / Praga | `3` | **Alvo** prioritário para inspeção e aplicação localizada. |
| **Azul Claro (Simulado)** | Área Tratada | `4` | Célula pós-pulverização (bomba acionada). |

---

## 💻 Guia Passo a Passo: Como Executar

### Pré-requisitos
* **Python 3.10 ou superior** instalado.
* Git instalado.

### 1. Clone o repositório e instale os pacotes

```bash
git clone https://github.com/rodolfozion1719/Robo_Agricola-EdgeAI.git
cd Robo_Agricola-EdgeAI
pip install -r requirements.txt
```

### 2. Executando com uma Imagem de Lavoura

Você pode passar qualquer foto de lavoura via linha de comando:

```bash
# Executa a simulação carregando a imagem fornecida:
python robo_agricola.py lavoura_2.png
```

* O robô processará a imagem, transformará em grade de navegação, posicionará a garagem e iniciará a missão.
* A animação do painel triplo será apresentada e o arquivo **`missao_robo.gif`** será gerado automaticamente.

### 3. Executando no Modo Padrão (Sem Imagem)

Caso rode sem passar arquivo:
```bash
python robo_agricola.py
```
O simulador usará a fazenda sintética baseada no grid original $10 \times 10$ da disciplina.

### 4. Executando no Google Colab

Basta abrir o arquivo no Google Colab e executar:
1. O Colab exibirá um botão **"Escolher arquivos"**.
2. Faça o upload de `lavoura_2.png` (ou cancele para usar o mapa padrão).
3. O painel interativo renderizará os passos diretamente no notebook.

### 5. Executando os Testes Automatizados

O sistema conta com testes que verificam raycasting, matriz inversa, falhas por bateria baixa e rotas bloqueadas:

```bash
python robo_agricola.py --testes
```

---

## 📊 Física da Energia e Dinâmica de Peso

* **Peso Inicial (Tanque Cheio):** $30\,\text{kg (chassi)} + 20\,\text{kg (calda)} = 50\,\text{kg}$.
* **Consumo por Bloco:** $\text{Consumo} = (1.5 + \text{litros} \times 0.05) \times \text{escala}$.
* **Impacto do Spot Spraying na Volta:**
  * Se pulverizou: retorna com peso mínimo ($30\,\text{kg}$), economizando bateria por bloco percorrido.
  * Se o alvo for saudável: retorna pesado ($50\,\text{kg}$), com maior gasto proporcional.
* **Custo da Bomba:** O acionamento elétrico da bomba de pulverização debita bateria proporcionalmente ao número de células cobertas.

---

## 📂 Artefatos Gerados

* `missao_robo.gif`: Animação visual completa dos 3 painéis (mundo físico, visão de máquina e telemetria).
* `odometria_vs_real.png`: Gráfico bidimensional comparando a rota teórica, o drift com ruído gaussiano e as correções com GPS.
