<div align="center">

# 🌱 Robô Agrícola Autônomo

**Simulador de navegação, percepção e tomada de decisão para robótica agrícola em ambiente 2D**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)](https://matplotlib.org/)

*Arquitetura híbrida (A\* + camada reativa), máquina de estados finitos (FSM), classificação óptica com Random Forest, sensoriamento por raycasting e odometria com ruído e correção por GPS.*

</div>

---

## 📌 Visão Geral

Este projeto simula um **robô agrícola autônomo** operando sobre um grid 2D com diferentes tipos de terreno, obstáculos conhecidos e imprevistos ("névoa de guerra"), restrições energéticas e tomada de decisão local inspirada em cenários de **Edge AI** (inferência embarcada na borda sem dependência de nuvem durante a operação).

A cada missão, o robô valida a viabilidade energética antes de partir, planeja o trajeto até a planta-alvo, reage a bloqueios detectados no caminho, analisa os dados ópticos da planta para decidir entre **pulverizar** ou **preservar**, retorna à base e gera relatórios de telemetria e odometria.

---

## ✨ Destaques da Arquitetura

| Módulo | O que faz no simulador |
| :--- | :--- |
| **🧭 Planejamento & Busca** | Calcula rotas com **A\*** (favorecendo trechos retos e ponderando o custo por terreno) e exibe um comparativo no terminal contra **BFS** e **Busca Gulosa** *(nós expandidos, custo e tempo)*. |
| **⚡ Camada Reativa & Raycasting** | Varre o ambiente via *raycasting* (`ler_sensor_1d` / `ler_sensor_raycast`), detecta obstáculos não mapeados e aciona frenagem/replanejamento antes de colidir. |
| **🔄 Máquina de Estados (FSM)** | Orquestra o ciclo da missão em estados explícitos: `VerificandoMissao` → `IndoParaAlvo` → `AnalisandoPlanta` → `Pulverizando` → `RetornandoBase` → `Concluido` (ou `FalhaCritica`). |
| **🌿 Classificação Óptica (ML)** | Usa `RandomForestClassifier` com múltiplas leituras ruidosas (`intensidade_verde`, `area_foliar_cm2`, `altura_cm`) e limiar de confiança com princípio de precaução. |
| **🔋 Energia, Peso & Cinemática** | Modela consumo por bloco, penalidade em área de `LAVOURA`, redução de massa após pulverização e aceleração em trechos retos. |
| **📡 Odometria & GPS** | Simula *drift* por ruído gaussiano e viés sistemático em comparação às correções por GPS, exportando o gráfico `odometria_vs_real.png`. |

---

## 🗂️ Estrutura do Repositório

```text
robo-agricola-autonomo/
├── robo_agricola_final.py   # Simulador completo, FSM, sensores, ML, visualização e testes
├── requirements.txt         # Dependências Python do projeto
├── .gitignore               # Arquivos temporários, caches e gráficos gerados
└── README.md                # Documentação do projeto
