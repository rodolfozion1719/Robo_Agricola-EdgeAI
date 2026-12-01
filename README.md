<div align="center">

# 🌱 Robô Agrícola Autônomo — Edge AI & Navegação Híbrida

**Simulador de percepção, navegação autônoma e tomada de decisão local para agricultura de precisão**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)](https://matplotlib.org/)

</div>

---

## 📌 Visão Geral

Este projeto simula um **robô agrícola autônomo** em ambiente de grid 2D com diferentes terrenos (corredor livre e lavoura densa), obstáculos dinâmicos/imprevistos ("névoa de guerra") e restrições energéticas estritas.

O projeto foi projetado com a filosofia de **Edge AI / On-Device Decision**: o robô realiza a inferência de inteligência artificial e o replanejamento reativo **100% localmente**, sem depender de conexão contínua de internet ou nuvem na lavoura.

---

## 🏗️ Arquitetura do Sistema e Fluxo do Código

O fluxo do robô combina uma **Máquina de Estados Finitos (FSM - State Pattern)**, uma **camada deliberativa** (A*), uma **camada reativa** (sensores ultrassônicos por raycasting) e o modelo de **Machine Learning** embarcado:

```mermaid
flowchart TD
    subgraph INICIO["01. Inicialização & Pré-voo"]
        A[Início: robo_agricola_final.py] --> B[Treinar Modelo ML: RandomForest]
        B --> C[Estado: VerificandoMissao]
        C -->|Simula rotas ida/volta| D{Energia suficiente\npara ida + pulv + volta?}
        D -- Não --> E[Estado: FalhaCritica]
        D -- Sim --> F[Estado: IndoParaAlvo]
    end

    subgraph NAVEGACAO_IDA["02. Deslocamento & Reação"]
        F --> G[Planejar Rota com A*]
        G --> H[Navegar Passo a Passo]
        H --> I{Raycast Sensor:\nObstáculo à frente?}
        I -- Sim --> J[Reflexo Reativo:\nRegistra no mapa & Replaneja A*]
        J --> H
        I -- Não --> K[Atualiza Odometria + Drift + GPS]
        K --> L{Chegou ao Alvo?}
        L -- Não --> H
        L -- Sim --> M[Estado: AnalisandoPlanta]
    end

    subgraph INFERENCIA["03. Edge AI (Decisão Local)"]
        M --> N[Leitura Óptica: Verde, Área Foliar, Altura]
        N --> O[Inferência Random Forest]
        O --> P{Confiança >= 70%?}
        P -- Não --> Q[Inconclusivo:\nPreservar por precaução]
        P -- Sim & Praga --> R[Estado: Pulverizando]
        P -- Sim & Saudável --> S[Estado: RetornandoBase]
        R --> T[Aciona Bomba & Esvazia Tanque]
        T --> S
        Q --> S
    end

    subgraph RETORNO["04. Retorno & Telemetria"]
        S --> U[Planejar Rota de Retorno A*]
        U --> V[Navegação: Carga mais leve/eficiente]
        V --> W[Estado: Concluido]
        W --> X[Relatório Terminal + Salvar odometria_vs_real.png]
    end
```

---

## 🧪 Cobertura de Testes Automatizados (`--testes`)

O modo de testes automatizados valida o funcionamento do robô em 7 cenários críticos sem abrir interface gráfica:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        SUÍTE DE TESTES AUTOMÁTICOS                     │
├───────────────────────┬────────────────────────────────────────────────┤
│ Teste                 │ O que é avaliado                               │
├───────────────────────┼────────────────────────────────────────────────┤
│ 1. Sensor 1D          │ Checagem de alcance, paradas em obstáculos     │
│ 2. Raycast em Grid    │ Colisão correta e detecção das bordas do mapa │
│ 3. Cenário Praga      │ Detecção de praga, pulverização e retorno      │
│ 4. Cenário Saudável   │ Classificação sem acionar bomba desnecessária  │
│ 5. Obstáculo Surpresa │ Reflexo imediato, replanejamento e desvio      │
│ 6. Alvo Bloqueado     │ Abortagem segura com FalhaCritica antes do fim │
│ 7. Bateria Baixa      │ Validação pré-voo impedindo decolagem inviável │
│ 8. Odometria Teórica  │ Cálculo de drift zerado em modo sem ruído      │
└───────────────────────┴────────────────────────────────────────────────┘
```

---

## 💻 Guia Passo a Passo: Como Executar

### Pré-requisitos
* **Python 3.10 ou superior** instalado na máquina.
* Git instalado (opcional, para clonar).

---

### Opção 1: Via Linha de Comando (Terminal / Prompt / PowerShell)

#### 1. Clone o repositório
```bash
git clone https://github.com/rodolfozion1719/Robo_Agricola-EdgeAI.git
cd Robo_Agricola-EdgeAI
```

#### 2. Crie e ative um ambiente virtual (recomendado)

* **No Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

* **No Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
  *(Se aparecer aviso de script restrito no PowerShell, execute antes: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

#### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

#### 4. Execute a simulação com animação gráfica
```bash
python robo_agricola_final.py
```
* Uma janela do `matplotlib` abrirá mostrando o mapa 2D, traçado da rota e telemetria em tempo real.
* Ao finalizar, um relatório detalhado será impresso no console e o arquivo `odometria_vs_real.png` será criado no diretório raiz.

#### 5. Execute a bateria de testes automatizados
```bash
python robo_agricola_final.py --testes
```
* Se tudo estiver correto, você verá a mensagem:
  ```text
  Todos os testes passaram (sensor, praga, saudavel, obstaculo imprevisto, alvo cercado, bateria insuficiente, odometria sem ruido).
  ```

---

### Opção 2: Pelo Visual Studio Code (VS Code)

1. Abra a pasta do projeto no VS Code: **File > Open Folder... > selecione `Robo_Agricola-EdgeAI`**.
2. Abra o terminal integrado com o atalho: `Ctrl + ~` (ou `Ctrl + '`).
3. Instale os requisitos no terminal:
   ```bash
   pip install -r requirements.txt
   ```
4. Abra o arquivo `robo_agricola_final.py` e clique no botão de **Play ▶ (Run Python File)** no canto superior direito.

---

## ⚙️ Configuração dos Cenários

No final de `robo_agricola_final.py` (dentro de `if __name__ == "__main__":`), você pode alterar as variáveis para testar diferentes situações:

```python
# 1. Alterne o diagnóstico da planta para testar os dois caminhos da IA:
CENARIO_TESTE = "PRAGA"      # Robô detecta praga e pulveriza
# CENARIO_TESTE = "SAUDAVEL" # Robô preserva a planta e retorna

# 2. Desative a animação caso queira execução instantânea no terminal:
robo = RoboAgricolaAutonomo(
    grid=MAPA_LAVOURA,
    grid_real=MAPA_REAL_SURPRESA,
    base=(0, 0),
    alvo=(7, 8),
    X_treino=X_treino,
    y_treino=y_treino,
    dados_alvo_sensor=leitura_simulada,
    animar=False,            # <-- altere para False para rodar sem tela
    gerar_grafico=True,
    seed=42,
)
```

---

## 📊 Saídas Geradas

* **Terminal:** Tabela comparativa de busca (**BFS vs Gulosa vs A***), logs passo a passo da FSM e balanço energético final.
* **Janela Gráfica:** Trajetória percorrida (ida e volta), níveis de bateria e estado do robô em tempo real.
* **`odometria_vs_real.png`:** Comparação gráfica entre odometria pura (*drift* por terreno escorregadio) e a correção periódica por GPS.

---

<div align="center">
  <sub>Projeto acadêmico e de pesquisa em robótica autônoma aplicada ao agronegócio.</sub>
</div>
