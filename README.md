# Robô Agrícola Autônomo (Simulador)

Simulador de navegação conceitual de robô autônomo com arquitetura *Edge AI* para tomada de decisão e inferência local no campo e decisão autônoma para um robô agrícola operando em um grid 2D. O projeto integra planejamento de rotas, resposta reativa a obstáculos imprevistos, gestão de energia/carga, classificação óptica de plantas com *Machine Learning* e simulação de odometria com correção por GPS.

## Funcionalidades

* **Arquitetura Híbrida (Deliberativa + Reativa):**
  * **Camada deliberativa:** planejamento de rotas com **A\*** (com desempate favorecendo retas e pesos por tipo de terreno) e comparativo de desempenho contra **BFS** e **Busca Gulosa**.
  * **Camada reativa:** varredura ultrassônica via *raycasting* (`ler_sensor_1d` / `ler_sensor_raycast`) capaz de detectar obstáculos não mapeados ("névoa de guerra") e acionar frenagem/replanejamento.
* **Máquina de Estados Finitos (FSM):** estados explícitos para validação pré-voo/pré-missão, deslocamento até o alvo, análise óptica da planta, pulverização localizada, retorno à base, conclusão e falha crítica.
* **Classificação Óptica (ML):** modelo `RandomForestClassifier` treinado com features simuladas (`intensidade_verde`, `area_foliar_cm2`, `altura_cm`), múltiplas leituras com ruído gaussiano e regra de confiança/precaução.
* **Energia, Peso e Cinemática:** consumo de bateria influenciado pelo terreno (`LAVOURA`) e pela carga do tanque (redução de massa após pulverização), aceleração em trechos retos e validação de reserva mínima antes de avançar.
* **Odometria e Incerteza:** comparação entre trajetória ideal/estimada, *drift* acumulado (ruído gaussiano e viés sistemático) e correções periódicas/por limiar de erro via GPS, gerando o gráfico `odometria_vs_real.png`.
* **Visualização e Testes:** animação em tempo real com `matplotlib` (compatível com scripts e notebooks) e bateria de testes automatizados via `--testes`.

## Estrutura do Projeto

```text
.
├── robo_agricola_final.py   # Código principal da simulação, FSM, sensores, IA e testes
├── requirements.txt         # Dependências Python
├── .gitignore               # Arquivos e artefatos ignorados pelo Git
└── README.md                # Documentação do projeto
