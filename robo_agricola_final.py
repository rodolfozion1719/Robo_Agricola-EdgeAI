"""
ROBO AGRICOLA AUTONOMO - TCA / UFJ  (versao final ampliada)

Mapa de onde cada recurso vem nas aulas:
  Aula 02  Arquitetura HIBRIDA: camada deliberativa (A*) + camada reativa (reflexo)
  Aula 03  Grid de ocupacao (0/1) + celula ~ tamanho do robo (1 celula = 1 x 1 m)
  Aula 04  Estado em variaveis tipadas (int/float/str/bool) + operadores relacionais
  Aula 06  Grid Map: 0 livre, 1 ocupado, "nevoa de guerra" (obstaculo ainda desconhecido)
  Aula 07  Convencao mapa[linha][coluna] == mapa[y][x]
  Aula 09  Cinematica em grid (2 DoF: N/S/L/O) e deslocamento vetorial d = sqrt(dx^2+dy^2)
  Aula 10  Sensor ultrassonico por Raycasting (ler_sensor_1d / ler_sensor_raycast)
  Aula 14  Busca em Largura x Busca Gulosa x A* (comparacao de custo computacional)
  Aula 15  Incerteza e odometria: ruido gaussiano, drift e correcao por GPS
"""
import io
import sys
import time
import heapq
import math
import random
import contextlib
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier

try:
    from IPython import get_ipython
    from IPython.display import display, clear_output
    EM_NOTEBOOK = get_ipython() is not None
except ImportError:
    EM_NOTEBOOK = False


# ----------------------------------------------------------------------------
# CONSTANTES (Aula 04: estado explicito e tipado, sem "numeros magicos")
# ----------------------------------------------------------------------------
LIVRE: int = 0
OBSTACULO: int = 1
LAVOURA: int = 2
ALVO: int = 3
PULVERIZADO: int = 4

# (delta_linha, delta_coluna). Norte = linha - 1 (topo da matriz), Sul = linha + 1
DIRECOES = [(-1, 0), (1, 0), (0, 1), (0, -1)]
NOMES_DIRECAO = {(-1, 0): "Norte", (1, 0): "Sul", (0, 1): "Leste", (0, -1): "Oeste"}

RESERVA_MINIMA_BATERIA: float = 15.0   # Aula 04: bateria_critica = bateria <= 15
FATOR_BATERIA_LAVOURA: float = 1.20    # Aula 05: consumo "depende do ambiente"
ALCANCE_SENSOR: int = 2                # blocos que o ultrassom enxerga a frente
MAX_REPLANEJAMENTOS: int = 8

LIMIAR_CONFIANCA: float = 70.0         # % minima da IA para decidir pulverizar
N_LEITURAS_OPTICAS: int = 5            # leituras por analise (media reduz ruido)
MAX_TENTATIVAS_IA: int = 3

SIGMA_LIVRE: float = 0.06              # Aula 15: ruido de translacao (solo firme)
SIGMA_LAVOURA: float = 0.15            # terra solta/lama -> mais patinagem
VIES_SISTEMATICO: float = 0.02         # pneu murcho (erro sistematico)
GPS_INTERVALO: int = 10                # passos entre correcoes por GPS
LIMITE_ERRO_GPS: float = 0.35          # corrige antes se o erro passar disso


# ----------------------------------------------------------------------------
# DADOS DE TREINAMENTO DA IA
# ----------------------------------------------------------------------------
CONTEUDO_CSV = "\n".join([
    "intensidade_verde,area_foliar_cm2,altura_cm,classe",
    "118,46.0,82.0,0",
    "115,50.5,85.0,0",
    "125,44.0,78.0,0",
    "130,42.5,75.0,0",
    "122,48.0,80.0,0",
    "110,52.0,88.0,0",
    "190,12.0,15.0,1",
    "185,10.5,12.0,1",
    "200,14.0,18.0,1",
    "195,11.0,14.0,1",
    "178,16.0,20.0,1",
    "205,9.5,11.0,1",
])


def carregar_dados_treinamento():
    df = pd.read_csv(io.StringIO(CONTEUDO_CSV))
    X = df.drop(columns=["classe"])
    y = df["classe"]
    return X, y


# ----------------------------------------------------------------------------
# SENSORES (Aula 10) - Raycasting
# ----------------------------------------------------------------------------
def ler_sensor_1d(corredor, alcance_maximo):
    """Conta blocos livres a frente, parando no obstaculo ou no alcance maximo."""
    distancia = 0
    for celula in corredor:
        if distancia >= alcance_maximo:      # sensor nao enxerga alem do alcance
            break
        if celula == OBSTACULO:              # impacto do raio
            break
        distancia += 1
    return distancia


def ler_sensor_raycast(grid, posicao, direcao, alcance_maximo):
    """Ultrassom 2D: lanca um raio celula a celula na direcao (dr, dc).
    Limites do mapa contam como parede (checagem de limites, T1 / Aula 10)."""
    linhas, colunas = len(grid), len(grid[0])
    corredor = []
    r, c = posicao
    for _ in range(alcance_maximo + 1):
        r, c = r + direcao[0], c + direcao[1]
        if not (0 <= r < linhas and 0 <= c < colunas):
            corredor.append(OBSTACULO)
            break
        corredor.append(OBSTACULO if grid[r][c] == OBSTACULO else LIVRE)
    return ler_sensor_1d(corredor, alcance_maximo)


# ----------------------------------------------------------------------------
# MAQUINA DE ESTADOS (padrao State) - camada deliberativa
# ----------------------------------------------------------------------------
class EstadoMissao(ABC):
    @abstractmethod
    def executar(self, robo):
        pass


class VerificandoMissao(EstadoMissao):
    """Pre-voo: so decola se existir rota E bateria para ir, pulverizar e voltar."""

    def executar(self, robo):
        robo.registrar_log("Pre-voo: validando rota e orcamento de energia...")
        ida = robo.calcular_rota_astar(robo.base, robo.alvo)
        volta = robo.calcular_rota_astar(robo.alvo, robo.base)
        if not ida or not volta:
            robo.mudar_estado(FalhaCritica("Alvo inacessivel no mapa conhecido"))
            return

        e_ida = robo.estimar_energia_rota(ida, robo.litros_tanque)
        e_volta_vazio = robo.estimar_energia_rota(volta, 0.0)
        e_volta_cheio = robo.estimar_energia_rota(volta, robo.litros_tanque)
        pior_caso = e_ida + max(robo.custo_bomba_pulverizacao + e_volta_vazio, e_volta_cheio)
        robo.energia_prevista = pior_caso
        sobra = robo.porcentagem_bateria - pior_caso

        print(
            f"[PRE-VOO] Energia prevista (pior caso, mapa conhecido): {pior_caso:.1f}% | "
            f"Bateria: {robo.porcentagem_bateria:.1f}% | Sobra: {sobra:.1f}% "
            f"(minimo {RESERVA_MINIMA_BATERIA:.0f}%)"
        )
        if sobra < RESERVA_MINIMA_BATERIA:
            robo.mudar_estado(FalhaCritica(
                f"Missao inviavel: faltam {RESERVA_MINIMA_BATERIA - sobra:.1f}% de bateria"
            ))
            return
        robo.mudar_estado(IndoParaAlvo())


class IndoParaAlvo(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log(
            f"Calculando rota expressa (A*) | Bat: {robo.porcentagem_bateria:.1f}%"
        )
        rota = robo.calcular_rota_astar(robo.posicao_atual, robo.alvo)

        if not rota:
            robo.mudar_estado(FalhaCritica("Caminho ate o alvo bloqueado por obstaculos"))
            return

        robo.rota_planejada = rota
        status = robo.navegar_rota(rota, fase="IDA")

        if status == "OK":
            robo.registrar_log(
                f"Alvo alcancado em {robo.tempo_simulado_ida:.2f}s | Bat: {robo.porcentagem_bateria:.1f}%"
            )
            robo.mudar_estado(AnalisandoPlanta())
        elif status == "BLOQUEADO":
            robo.replanejar()          # devolve o controle a camada deliberativa
        elif status == "ABORTAR":
            robo.mudar_estado(RetornandoBase())


class AnalisandoPlanta(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log("Capturando dados opticos e analisando planta...")
        robo.renderizar_simulacao(pausa=0.25)

        predicao, confianca = 0, 0.0
        for tentativa in range(1, MAX_TENTATIVAS_IA + 1):
            leituras = robo.ler_sensor_optico(N_LEITURAS_OPTICAS)
            probas = robo.modelo_ml.predict_proba(leituras).mean(axis=0)
            predicao = int(np.argmax(probas))
            confianca = float(probas[predicao]) * 100.0
            if confianca >= LIMIAR_CONFIANCA:
                break
            robo.registrar_log(
                f"IA incerta ({confianca:.0f}%) - nova leitura {tentativa}/{MAX_TENTATIVAS_IA}"
            )

        if confianca < LIMIAR_CONFIANCA:     # principio da precaucao
            robo.diagnostico_ia = f"INCONCLUSIVO ({confianca:.0f}% conf.) -> PRESERVAR"
            robo.registrar_log("IA inconclusiva: nao pulveriza (precaucao)")
            robo.renderizar_simulacao(pausa=0.30)
            robo.mudar_estado(RetornandoBase())
        elif predicao == 1:
            robo.diagnostico_ia = f"PRAGA ({confianca:.0f}% conf.) -> PULVERIZAR"
            robo.registrar_log(
                f"IA: PRAGA ({confianca:.0f}%) | Bat: {robo.porcentagem_bateria:.1f}%"
            )
            robo.renderizar_simulacao(pausa=0.30)
            robo.mudar_estado(Pulverizando())
        else:
            robo.diagnostico_ia = f"SAUDAVEL ({confianca:.0f}% conf.) -> PRESERVAR"
            robo.registrar_log(
                f"IA: SAUDAVEL ({confianca:.0f}%) | Bat: {robo.porcentagem_bateria:.1f}%"
            )
            robo.renderizar_simulacao(pausa=0.30)
            robo.mudar_estado(RetornandoBase())


class Pulverizando(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log("Acionando bicos de pulverizacao localizada...")

        if not robo.consumir_bateria(robo.custo_bomba_pulverizacao):
            robo.mudar_estado(FalhaCritica("Bateria insuficiente para acionar a bomba"))
            return

        robo.energia_gasta_pulverizacao += robo.custo_bomba_pulverizacao
        robo.litros_aplicados = robo.litros_tanque
        robo.litros_tanque = 0.0
        robo.pulverizou_alvo = True

        r, c = robo.alvo
        robo.grid[r][c] = PULVERIZADO

        print(
            f"[PULVERIZACAO] Bomba acionada (-{robo.custo_bomba_pulverizacao:.1f}%) | "
            f"Tanque: 0.0L ({robo.peso_total_kg:.1f}kg) | "
            f"Bateria: {robo.porcentagem_bateria:.1f}%"
        )
        robo.registrar_log(
            f"Pulverizado! Peso: {robo.peso_total_kg:.0f}kg | Bat: {robo.porcentagem_bateria:.1f}%"
        )
        robo.renderizar_simulacao(pausa=0.30)
        robo.mudar_estado(RetornandoBase())


class RetornandoBase(EstadoMissao):
    def executar(self, robo):
        leve = robo.pulverizou_alvo
        modo_carga = f"LEVE ({robo.peso_chassi_kg:.0f}kg)" if leve else f"PESADO ({robo.peso_total_kg:.0f}kg)"
        robo.registrar_log(
            f"Retornando a Base [{modo_carga}] | Bat: {robo.porcentagem_bateria:.1f}%"
        )

        rota = robo.calcular_rota_astar(robo.posicao_atual, robo.base)
        if not rota:
            robo.mudar_estado(FalhaCritica("Sem rota de retorno a base"))
            return

        robo.rota_planejada = rota
        status = robo.navegar_rota(rota, fase="VOLTA")

        if status == "OK":
            robo.mudar_estado(Concluido())
        elif status == "BLOQUEADO":
            robo.replanejar()


class Concluido(EstadoMissao):
    def executar(self, robo):
        if robo.missao_abortada:
            robo.registrar_log(f"MISSAO ABORTADA - retorno seguro. Bat: {robo.porcentagem_bateria:.1f}%")
        else:
            robo.registrar_log(
                f"MISSAO CONCLUIDA! Bateria final: {robo.porcentagem_bateria:.1f}%"
            )
        robo.renderizar_simulacao(pausa=0.20)
        robo.ativo = False


class FalhaCritica(EstadoMissao):
    def __init__(self, motivo=""):
        self.motivo = motivo

    def executar(self, robo):
        robo.motivo_falha = self.motivo
        robo.registrar_log(f"FALHA CRITICA! {self.motivo} | Bat: {robo.porcentagem_bateria:.1f}%")
        robo.renderizar_simulacao(pausa=0.20)
        robo.ativo = False


# ----------------------------------------------------------------------------
# ROBO
# ----------------------------------------------------------------------------
class RoboAgricolaAutonomo:
    def __init__(self, grid, base, alvo, X_treino, y_treino, dados_alvo_sensor,
                 grid_real=None, animar=True, gerar_grafico=True, seed=42,
                 usar_ruido=True, bateria_inicial=100.0):
        # Mapa que o robo CONHECE (crenca) x mapa REAL (so o sensor revela - nevoa de guerra)
        self.grid = [linha[:] for linha in grid]
        self.grid_real = [linha[:] for linha in (grid_real if grid_real is not None else grid)]
        self.linhas = len(self.grid)
        self.colunas = len(self.grid[0])
        self.base = base
        self.alvo = alvo
        self.posicao_atual = base
        self.grid[alvo[0]][alvo[1]] = ALVO
        self.grid_real[alvo[0]][alvo[1]] = ALVO

        self.animar = animar
        self.gerar_grafico = gerar_grafico
        self.usar_ruido = usar_ruido
        self.rng = random.Random(seed)

        self.capacidade_bateria = 100.0
        self.carga_bateria = float(bateria_inicial)
        self.peso_chassi_kg = 30.0
        self.capacidade_tanque_l = 20.0
        self.litros_tanque = 20.0
        self.litros_aplicados = 0.0
        self.custo_bomba_pulverizacao = 15.0
        self.alcance_sensor = ALCANCE_SENSOR

        self.velocidade_base_bps = 2.0
        self.aceleracao_reta_bps2 = 1.2
        self.velocidade_max_ida_bps = 5.0
        self.velocidade_max_volta_bps = 4.0
        self.velocidade_atual_bps = self.velocidade_base_bps
        self.fator_escala_animacao = 0.16

        self.distancia_ida = 0
        self.distancia_volta = 0
        self.tempo_simulado_ida = 0.0
        self.tempo_simulado_volta = 0.0
        self.tempo_real_ida = 0.0
        self.tempo_real_volta = 0.0
        self.energia_gasta_ida = 0.0
        self.energia_gasta_pulverizacao = 0.0
        self.energia_gasta_volta = 0.0
        self.energia_prevista = 0.0
        self.pulverizou_alvo = False
        self.missao_abortada = False
        self.motivo_falha = ""
        self.diagnostico_ia = "Aguardando chegada ao alvo..."
        self.dados_alvo_sensor = dados_alvo_sensor

        # Camada reativa
        self.reflexos_ativados = 0
        self.replanejamentos = 0
        self.obstaculos_descobertos = []

        # Odometria (Aula 15): ideal x real com GPS x real sem correcao
        self.odom = [float(base[0]), float(base[1])]
        self.real_gps = [float(base[0]), float(base[1])]
        self.real_livre = [float(base[0]), float(base[1])]
        self.hist_odom = [tuple(self.odom)]
        self.hist_real_gps = [tuple(self.real_gps)]
        self.hist_real_livre = [tuple(self.real_livre)]
        self.hist_erro_gps = [0.0]
        self.hist_erro_livre = [0.0]
        self.erro_odometria = 0.0
        self.erro_odometria_max = 0.0
        self.correcoes_gps = 0
        self.passos_desde_gps = 0

        self.contagem_direcoes = {nome: 0 for nome in NOMES_DIRECAO.values()}
        self.historico_ida = [base]
        self.historico_volta = []
        self.rota_planejada = []
        self.logs = []

        self.ativo = True
        self.estado_atual = VerificandoMissao()
        self.modelo_ml = self._treinar_modelo(X_treino, y_treino)

        if self.animar:
            if not EM_NOTEBOOK:
                plt.ion()
            self.fig, (self.ax_mapa, self.ax_painel) = plt.subplots(
                1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
            )

    # ---------------- propriedades de estado ----------------
    @property
    def porcentagem_bateria(self):
        bruto = (self.carga_bateria / self.capacidade_bateria) * 100.0
        return round(max(0.0, min(100.0, bruto)), 2)

    @property
    def status_bateria(self):
        pct = self.porcentagem_bateria
        if pct > 50.0:
            return "OTIMA"
        if pct >= 20.0:
            return "ALERTA"
        return "CRITICA"

    @property
    def peso_total_kg(self):
        return self.peso_chassi_kg + self.litros_tanque

    @property
    def consumo_por_bloco(self):
        return 1.5 + (self.litros_tanque * 0.05)

    @property
    def nome_estado(self):
        return self.estado_atual.__class__.__name__

    def consumir_bateria(self, percentual_gasto):
        if self.porcentagem_bateria < round(percentual_gasto, 4):
            self.carga_bateria = 0.0
            return False
        nova_carga = self.carga_bateria - percentual_gasto
        self.carga_bateria = max(0.0, round(nova_carga, 4))
        return True

    def _treinar_modelo(self, X, y):
        modelo = RandomForestClassifier(n_estimators=20, random_state=42)
        modelo.fit(X, y)
        self.registrar_log(
            f"IA treinada | Bateria inicial: {self.porcentagem_bateria:.1f}%"
        )
        return modelo

    def mudar_estado(self, novo_estado):
        self.estado_atual = novo_estado

    def registrar_log(self, mensagem):
        self.logs.append(f"• {mensagem}")
        if len(self.logs) > 6:
            self.logs.pop(0)

    # ---------------- sensores ----------------
    def ler_sensor_optico(self, n):
        """n leituras (verde, area, altura) com ruido gaussiano -> DataFrame."""
        sigmas = (4.0, 1.0, 1.5)
        linhas = []
        for _ in range(n):
            if self.usar_ruido:
                linhas.append([max(0.1, self.rng.gauss(v, s))
                               for v, s in zip(self.dados_alvo_sensor, sigmas)])
            else:
                linhas.append(list(self.dados_alvo_sensor))
        return pd.DataFrame(
            linhas, columns=["intensidade_verde", "area_foliar_cm2", "altura_cm"]
        )

    def varrer_sensor(self, direcao):
        """Ultrassom: le o mundo REAL e atualiza o mapa CONHECIDO (Aulas 6 e 10)."""
        dist = ler_sensor_raycast(self.grid_real, self.posicao_atual, direcao, self.alcance_sensor)
        if dist < self.alcance_sensor:
            r = self.posicao_atual[0] + direcao[0] * (dist + 1)
            c = self.posicao_atual[1] + direcao[1] * (dist + 1)
            if 0 <= r < self.linhas and 0 <= c < self.colunas and self.grid[r][c] != OBSTACULO:
                self.grid[r][c] = OBSTACULO
                self.obstaculos_descobertos.append((r, c))
                self.registrar_log(f"Sensor: obstaculo novo em {(r, c)} a {dist + 1} bl")
                print(f"[SENSOR] Obstaculo imprevisto detectado em {(r, c)} (dist. {dist + 1})")
        return dist

    # ---------------- ciclo principal ----------------
    def operar(self):
        print("=" * 74)
        print(
            f"INICIANDO MISSAO | Base: {self.base} -> Alvo: {self.alvo} | "
            f"Bateria Inicial: {self.porcentagem_bateria:.1f}% ({self.status_bateria})"
        )
        print("=" * 74)
        self.comparar_algoritmos()
        self.renderizar_simulacao(pausa=0.20)
        while self.ativo:
            self.estado_atual.executar(self)
        self.imprimir_relatorio_final()
        if self.gerar_grafico:
            self.plotar_odometria()
        if self.animar and not EM_NOTEBOOK:
            plt.ioff()
            plt.show()

    def replanejar(self):
        self.replanejamentos += 1
        if self.replanejamentos > MAX_REPLANEJAMENTOS:
            self.mudar_estado(FalhaCritica("Excesso de replanejamentos (mapa muito bloqueado)"))
        else:
            self.registrar_log(
                f"Reflexo -> Deliberativo: replanejando ({self.replanejamentos}/{MAX_REPLANEJAMENTOS})"
            )

    # ---------------- planejamento (Aula 14) ----------------
    def buscar_rota(self, origem, destino, algoritmo="astar"):
        """Retorna (caminho, nos_expandidos, custo_terreno). algoritmo: bfs | guloso | astar."""
        def heuristica(ponto):
            manhattan = abs(ponto[0] - destino[0]) + abs(ponto[1] - destino[1])
            if algoritmo != "astar":
                return manhattan
            dx1, dy1 = ponto[0] - destino[0], ponto[1] - destino[1]
            dx2, dy2 = origem[0] - destino[0], origem[1] - destino[1]
            return manhattan + abs(dx1 * dy2 - dx2 * dy1) * 0.001   # desempate: prefere retas

        fila = [(0.0, 0, origem)]
        contador = 0
        veio_de = {}
        custo_g = {origem: 0}
        fechados = set()
        expandidos = 0

        while fila:
            _, _, atual = heapq.heappop(fila)
            if atual in fechados:
                continue
            fechados.add(atual)
            expandidos += 1

            if atual == destino:
                caminho = []
                no = atual
                while no in veio_de:
                    caminho.append(no)
                    no = veio_de[no]
                caminho.reverse()
                custo = sum(3 if self.grid[r][c] == LAVOURA else 1 for r, c in caminho)
                return caminho, expandidos, custo

            for dr, dc in DIRECOES:
                nr, nc = atual[0] + dr, atual[1] + dc
                if not (0 <= nr < self.linhas and 0 <= nc < self.colunas):
                    continue
                celula = self.grid[nr][nc]
                if celula == OBSTACULO:
                    continue
                vizinho = (nr, nc)
                custo_passo = 1 if algoritmo == "bfs" else (3 if celula == LAVOURA else 1)
                novo_g = custo_g[atual] + custo_passo

                if algoritmo == "guloso":
                    if vizinho in custo_g:        # guloso nunca revisa decisoes
                        continue
                    f_score = heuristica(vizinho)
                elif algoritmo == "bfs":
                    if vizinho in custo_g and novo_g >= custo_g[vizinho]:
                        continue
                    f_score = novo_g
                else:
                    if vizinho in custo_g and novo_g >= custo_g[vizinho]:
                        continue
                    f_score = novo_g + heuristica(vizinho)

                custo_g[vizinho] = novo_g
                veio_de[vizinho] = atual
                contador += 1
                heapq.heappush(fila, (f_score, contador, vizinho))
        return None, expandidos, None

    def calcular_rota_astar(self, origem, destino):
        caminho, _, _ = self.buscar_rota(origem, destino, "astar")
        return caminho

    def estimar_energia_rota(self, rota, litros):
        consumo = 1.5 + litros * 0.05
        return sum(
            consumo * (FATOR_BATERIA_LAVOURA if self.grid[r][c] == LAVOURA else 1.0)
            for r, c in rota
        )

    def comparar_algoritmos(self):
        print("\nCOMPARATIVO DE BUSCA (Aula 14) - Base -> Alvo no mapa conhecido")
        print(f"{'Algoritmo':<14}{'Passos':>7}{'Custo terreno':>15}{'Energia ida':>13}{'Nos expandidos':>16}{'Tempo (us)':>12}")
        print("-" * 77)
        for nome, rotulo in (("bfs", "Largura/BFS"), ("guloso", "Gulosa"), ("astar", "A*")):
            t0 = time.perf_counter()
            caminho, expandidos, custo = self.buscar_rota(self.base, self.alvo, nome)
            dt = (time.perf_counter() - t0) * 1e6
            if caminho is None:
                print(f"{rotulo:<14}{'sem rota':>7}")
                continue
            energia = self.estimar_energia_rota(caminho, self.litros_tanque)
            print(f"{rotulo:<14}{len(caminho):>7}{custo:>15}{energia:>12.1f}%{expandidos:>16}{dt:>12.0f}")
        print("-" * 77 + "\n")

    # ---------------- bateria e odometria ----------------
    def reserva_suficiente(self, passo, gasto_passo):
        """Limite inferior de energia para terminar a missao a partir de 'passo'."""
        ida_restante = abs(passo[0] - self.alvo[0]) + abs(passo[1] - self.alvo[1])
        volta = abs(self.alvo[0] - self.base[0]) + abs(self.alvo[1] - self.base[1])
        necessario = gasto_passo + ida_restante * self.consumo_por_bloco + max(
            self.custo_bomba_pulverizacao + volta * 1.5, volta * self.consumo_por_bloco
        )
        return self.porcentagem_bateria - necessario >= RESERVA_MINIMA_BATERIA - 5.0

    def atualizar_odometria(self, direcao, terreno):
        """Aula 15: a crenca (odom) assume movimento perfeito; o mundo real escorrega."""
        dr, dc = direcao
        self.odom[0] += dr
        self.odom[1] += dc
        sigma = SIGMA_LAVOURA if terreno == LAVOURA else SIGMA_LIVRE
        if self.usar_ruido:
            k = 1.0 - VIES_SISTEMATICO
            inc = (self.rng.gauss(dr * k, sigma), self.rng.gauss(dc * k, sigma))
        else:
            inc = (float(dr), float(dc))
        for estado in (self.real_gps, self.real_livre):
            estado[0] += inc[0]
            estado[1] += inc[1]

        self.erro_odometria = math.hypot(self.odom[0] - self.real_gps[0], self.odom[1] - self.real_gps[1])
        erro_livre = math.hypot(self.odom[0] - self.real_livre[0], self.odom[1] - self.real_livre[1])
        self.erro_odometria_max = max(self.erro_odometria_max, self.erro_odometria)
        self.hist_odom.append(tuple(self.odom))
        self.hist_real_gps.append(tuple(self.real_gps))
        self.hist_real_livre.append(tuple(self.real_livre))
        self.hist_erro_gps.append(self.erro_odometria)
        self.hist_erro_livre.append(erro_livre)

        self.passos_desde_gps += 1
        if self.passos_desde_gps >= GPS_INTERVALO or self.erro_odometria > LIMITE_ERRO_GPS:
            # GPS informa a posicao absoluta e o controle recentra o robo na celula
            self.real_gps = [self.odom[0] + self.rng.gauss(0, 0.02) if self.usar_ruido else self.odom[0],
                             self.odom[1] + self.rng.gauss(0, 0.02) if self.usar_ruido else self.odom[1]]
            self.correcoes_gps += 1
            self.passos_desde_gps = 0

    # ---------------- navegacao: camada REATIVA sobre a rota deliberativa ----------------
    def navegar_rota(self, rota, fase="IDA"):
        """Retorna 'OK', 'BLOQUEADO' (reflexo), 'ABORTAR' (bateria) ou 'FALHA'."""
        inicio_real = time.perf_counter()
        direcao_anterior = None
        vel_teto = (
            self.velocidade_max_ida_bps
            if fase == "IDA"
            else self.velocidade_max_volta_bps
        )
        total_passos = len(rota)
        resultado = "OK"

        if fase == "VOLTA" and not self.historico_volta:
            self.historico_volta.append(self.posicao_atual)

        for indice, passo in enumerate(rota, start=1):
            direcao_atual = (
                passo[0] - self.posicao_atual[0],
                passo[1] - self.posicao_atual[1],
            )

            # --- REFLEXO: sensor tem prioridade sobre o plano (Aula 02) ---
            self.varrer_sensor(direcao_atual)
            a_frente = rota[indice - 1: indice - 1 + self.alcance_sensor]
            if any(self.grid[r][c] == OBSTACULO for r, c in a_frente):
                self.reflexos_ativados += 1
                self.registrar_log("REFLEXO: freio! rota bloqueada a frente")
                print(f"[REFLEXO] Freio acionado em {self.posicao_atual}: rota bloqueada, replanejando...")
                self.renderizar_simulacao(pausa=0.25)
                resultado = "BLOQUEADO"
                break

            terreno_destino = self.grid[passo[0]][passo[1]]
            gasto_passo = self.consumo_por_bloco * (
                FATOR_BATERIA_LAVOURA if terreno_destino == LAVOURA else 1.0
            )

            if fase == "IDA" and not self.reserva_suficiente(passo, gasto_passo):
                self.missao_abortada = True
                self.registrar_log("Reserva de bateria insuficiente: abortando")
                print("[ABORTAR] Bateria nao cobre ida + retorno. Voltando a base.")
                resultado = "ABORTAR"
                break

            if not self.consumir_bateria(gasto_passo):
                self.registrar_log("Bateria esgotada durante o deslocamento!")
                self.mudar_estado(FalhaCritica("Bateria esgotada durante o deslocamento"))
                resultado = "FALHA"
                break

            if direcao_atual == direcao_anterior and terreno_destino != LAVOURA:
                self.velocidade_atual_bps = min(
                    vel_teto, self.velocidade_atual_bps + self.aceleracao_reta_bps2
                )
            else:
                self.velocidade_atual_bps = self.velocidade_base_bps

            dt_passo = 1.0 / self.velocidade_atual_bps
            self.posicao_atual = passo
            direcao_anterior = direcao_atual
            self.contagem_direcoes[NOMES_DIRECAO[direcao_atual]] += 1
            self.atualizar_odometria(direcao_atual, terreno_destino)

            if fase == "IDA":
                self.distancia_ida += 1
                self.energia_gasta_ida += gasto_passo
                self.tempo_simulado_ida += dt_passo
                self.historico_ida.append(passo)
                tempo_acumulado = self.tempo_simulado_ida
            else:
                self.distancia_volta += 1
                self.energia_gasta_volta += gasto_passo
                self.tempo_simulado_volta += dt_passo
                self.historico_volta.append(passo)
                tempo_acumulado = self.tempo_simulado_volta

            print(
                f"[{fase:<5} {indice:02d}/{total_passos:02d}] "
                f"{NOMES_DIRECAO[direcao_atual]:<6} Pos: {passo} | Vel: {self.velocidade_atual_bps:.1f} bl/s | "
                f"Tempo {fase}: {tempo_acumulado:.2f}s | "
                f"Bateria: {self.porcentagem_bateria:5.1f}% (-{gasto_passo:.2f}%) | "
                f"Erro odom: {self.erro_odometria:.2f}"
            )

            pausa_otimizada = max(
                0.03, dt_passo * self.fator_escala_animacao
            )
            deve_renderizar = (
                (not EM_NOTEBOOK)
                or (indice % 2 == 0)
                or (indice == total_passos)
            )
            if deve_renderizar:
                self.renderizar_simulacao(pausa=pausa_otimizada)

        duracao_real = time.perf_counter() - inicio_real
        if fase == "IDA":
            self.tempo_real_ida += duracao_real
        else:
            self.tempo_real_volta += duracao_real

        self.velocidade_atual_bps = 0.0
        return resultado

    def renderizar_simulacao(self, pausa=0.08):
        if not self.animar:
            return
        self.ax_mapa.clear()
        self.ax_painel.clear()

        cores = {
            0: [0.92, 0.85, 0.72],
            1: [0.25, 0.27, 0.30],
            2: [0.28, 0.65, 0.32],
            3: [0.90, 0.30, 0.15],
            4: [0.15, 0.70, 0.75],
        }
        img_grid = np.zeros((self.linhas, self.colunas, 3))
        for r in range(self.linhas):
            for c in range(self.colunas):
                img_grid[r, c] = cores.get(self.grid[r][c], [1.0, 1.0, 1.0])

        self.ax_mapa.imshow(img_grid, origin="upper")
        self.ax_mapa.set_xticks(np.arange(-0.5, self.colunas, 1), minor=True)
        self.ax_mapa.set_yticks(np.arange(-0.5, self.linhas, 1), minor=True)
        self.ax_mapa.grid(
            which="minor", color="white", linestyle="-", linewidth=0.8, alpha=0.5
        )
        self.ax_mapa.set_xticks(range(self.colunas))
        self.ax_mapa.set_yticks(range(self.linhas))

        if len(self.historico_ida) > 1:
            ys, xs = zip(*self.historico_ida)
            self.ax_mapa.plot(
                xs, ys, color=(0.12, 0.53, 0.90), linestyle="--", linewidth=2.6, label="Ida"
            )
        if len(self.historico_volta) > 1:
            ys, xs = zip(*self.historico_volta)
            self.ax_mapa.plot(
                xs, ys, color=(1.0, 0.84, 0.0), linestyle="-", linewidth=2.6, label="Volta"
            )

        self.ax_mapa.scatter(
            self.base[1],
            self.base[0],
            s=260,
            color=(0.05, 0.28, 0.63),
            marker="s",
            edgecolors="white",
            zorder=4,
        )
        self.ax_mapa.text(
            self.base[1],
            self.base[0],
            "A",
            color="white",
            ha="center",
            va="center",
            fontweight="bold",
            zorder=5,
        )

        self.ax_mapa.scatter(
            self.posicao_atual[1],
            self.posicao_atual[0],
            s=320,
            color="black",
            marker="o",
            edgecolors="yellow",
            linewidth=2.5,
            zorder=6,
        )
        self.ax_mapa.text(
            self.posicao_atual[1],
            self.posicao_atual[0],
            "R",
            color="yellow",
            ha="center",
            va="center",
            fontweight="bold",
            zorder=7,
        )

        self.ax_mapa.set_title(
            "Mapa Agricola Otimizado — Navegacao A*", fontsize=12, fontweight="bold"
        )

        legendas = [
            mpatches.Patch(color=cores[0], label="Corredor Livre (0)"),
            mpatches.Patch(color=cores[1], label="Obstaculo (1)"),
            mpatches.Patch(color=cores[2], label="Lavoura (2)"),
            mpatches.Patch(color=cores[3], label="Alvo (3)"),
            mpatches.Patch(color=cores[4], label="Pulverizado (4)"),
        ]
        self.ax_mapa.legend(
            handles=legendas,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
            fontsize=8,
        )

        self.ax_painel.axis("off")
        self.ax_painel.set_xlim(0, 10)
        self.ax_painel.set_ylim(0, 10)
        self.ax_painel.set_title(
            "Telemetria de Bateria e Cinematica", fontsize=12, fontweight="bold"
        )

        pct_bat = self.porcentagem_bateria
        if pct_bat > 50.0:
            cor_bat = (0.18, 0.49, 0.20)
        elif pct_bat >= 20.0:
            cor_bat = (0.98, 0.66, 0.15)
        else:
            cor_bat = (0.78, 0.16, 0.16)

        self.ax_painel.add_patch(
            mpatches.Rectangle(
                (0.4, 8.65), 9.2, 0.85, facecolor=(0.88, 0.88, 0.88), edgecolor="black"
            )
        )
        self.ax_painel.add_patch(
            mpatches.Rectangle(
                (0.4, 8.65), 9.2 * (pct_bat / 100.0), 0.85, facecolor=cor_bat
            )
        )
        self.ax_painel.text(
            5.0,
            9.07,
            f"BATERIA: {pct_bat:.1f}%  [{self.status_bateria}]",
            ha="center",
            va="center",
            color="black",
            fontweight="bold",
            fontsize=10.5,
        )

        texto_telemetria = (
            f"Estado FSM:          {self.nome_estado}\n"
            f"Posicao / Veloc.:    {self.posicao_atual}  |  {self.velocidade_atual_bps:.1f} blocos/s\n"
            f"Carga / Peso Total:  {self.litros_tanque:.1f} L  |  {self.peso_total_kg:.1f} kg\n"
            f"Bateria Atual:       {pct_bat:.1f}% (Consumo: {self.consumo_por_bloco:.2f}%/bloco)\n"
            f"--------------------------------------------\n"
            f"Tempo de Ida (Sim.): {self.tempo_simulado_ida:.2f} s ({self.distancia_ida} blocos)\n"
            f"Tempo Volta (Sim.):  {self.tempo_simulado_volta:.2f} s ({self.distancia_volta} blocos)\n"
            f"Gasto Energ. Fases:  Ida {self.energia_gasta_ida:.1f}% | Pulv {self.energia_gasta_pulverizacao:.1f}% | Volta {self.energia_gasta_volta:.1f}%\n"
            f"--------------------------------------------\n"
            f"--------------------------------------------\n"
            f"Odometria (erro):    {self.erro_odometria:.2f} bl | max {self.erro_odometria_max:.2f} | GPS fix: {self.correcoes_gps}\n"
            f"Reflexos / Replans:  {self.reflexos_ativados} / {self.replanejamentos}  | Obst. novos: {len(self.obstaculos_descobertos)}\n"
            f"Diagnostico IA:      {self.diagnostico_ia}"
        )
        self.ax_painel.text(
            0.4,
            8.3,
            texto_telemetria,
            va="top",
            ha="left",
            fontsize=9.0,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=(0.96, 0.97, 0.98),
                edgecolor=(0.69, 0.75, 0.77),
            ),
        )

        texto_logs = "LOG DE TELEMETRIA:\n" + "\n".join(self.logs)
        self.ax_painel.text(
            0.4,
            2.65,
            texto_logs,
            va="top",
            ha="left",
            fontsize=8.3,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=(1.0, 0.99, 0.91),
                edgecolor=(0.98, 0.75, 0.18),
            ),
        )

        plt.tight_layout()

        if EM_NOTEBOOK:
            clear_output(wait=True)
            display(self.fig)
            time.sleep(pausa)
        else:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(pausa)

    # ---------------- relatorios ----------------
    def imprimir_relatorio_final(self):
        energia_total = (
            self.energia_gasta_ida + self.energia_gasta_pulverizacao + self.energia_gasta_volta
        )
        tempo_ida_padrao = float(self.distancia_ida)
        ganho_tempo_ida = (
            ((tempo_ida_padrao - self.tempo_simulado_ida) / tempo_ida_padrao) * 100.0
            if tempo_ida_padrao > 0
            else 0.0
        )
        # Aula 9: deslocamento vetorial (linha reta) x caminho percorrido no grid (2 DoF)
        dy = self.alvo[0] - self.base[0]
        dx = self.alvo[1] - self.base[1]
        d_euclid = math.hypot(dx, dy)
        d_manhattan = abs(dx) + abs(dy)
        peso_ida = self.peso_chassi_kg + self.capacidade_tanque_l
        consumo_ida_nominal = 1.5 + self.capacidade_tanque_l * 0.05

        print("\n" + "=" * 74)
        print("RELATORIO FINAL DE TELEMETRIA, BATERIA E DESEMPENHO DE NAVEGACAO")
        print("=" * 74)
        print(f"Status Final da Missao     : {self.nome_estado}"
              + (f" (ABORTADA)" if self.missao_abortada else "")
              + (f" - {self.motivo_falha}" if self.motivo_falha else ""))
        print(f"Diagnostico da IA (RF)     : {self.diagnostico_ia}")
        print(
            f"Distancia Percorrida       : {self.distancia_ida + self.distancia_volta} blocos "
            f"({self.distancia_ida} ida + {self.distancia_volta} volta)"
        )
        print(
            f"Deslocamento Vetorial A->B : {d_euclid:.2f} bl em linha reta | "
            f"Manhattan minimo: {d_manhattan} bl | Desvio na ida: "
            f"{(self.distancia_ida - d_manhattan) if self.distancia_ida else 0:+d} bl"
        )
        print(
            f"Direcoes (N/S/L/O)         : "
            + " | ".join(f"{k} {v}" for k, v in self.contagem_direcoes.items())
        )
        print(
            f"Tempo de Ida Otimizado     : {self.tempo_simulado_ida:.2f} s simulados "
            f"({ganho_tempo_ida:.1f}% mais rapido que 1.0 bl/s | Real: {self.tempo_real_ida:.2f} s)"
        )
        print(
            f"Tempo de Volta             : {self.tempo_simulado_volta:.2f} s simulados "
            f"(Real: {self.tempo_real_volta:.2f} s)"
        )
        print(
            f"Consumo na Ida ({peso_ida:.1f} kg)   : {self.energia_gasta_ida:.2f}% "
            f"({consumo_ida_nominal:.2f}%/bloco; lavoura x{FATOR_BATERIA_LAVOURA})"
        )
        print(f"Consumo na Pulverizacao    : {self.energia_gasta_pulverizacao:.2f}%")
        print(
            f"Consumo na Volta ({self.peso_total_kg:.1f} kg) : {self.energia_gasta_volta:.2f}% "
            f"({self.consumo_por_bloco:.2f}%/bloco)"
        )
        if self.pulverizou_alvo and self.distancia_volta > 0:
            blocos_ida = max(self.distancia_ida, 1)
            blocos_volta = max(self.distancia_volta, 1)
            por_bloco_ida = self.energia_gasta_ida / blocos_ida
            por_bloco_volta = self.energia_gasta_volta / blocos_volta
            print(
                f"Economia de Peso na Volta  : {por_bloco_ida - por_bloco_volta:.2f}%/bloco poupados "
                f"com tanque vazio ({self.litros_aplicados:.0f} L aplicados)"
            )
        print(
            f"Camada Reativa             : {self.reflexos_ativados} reflexo(s) | "
            f"{self.replanejamentos} replanejamento(s) | "
            f"obstaculos novos: {self.obstaculos_descobertos}"
        )
        print(
            f"Odometria (Aula 15)        : erro final {self.erro_odometria:.2f} bl | "
            f"max com GPS {self.erro_odometria_max:.2f} bl | "
            f"max SEM correcao {max(self.hist_erro_livre):.2f} bl | "
            f"{self.correcoes_gps} correcao(oes) GPS"
        )
        print(
            f"PORCENTAGEM BATERIA FINAL  : {self.porcentagem_bateria:.2f}% "
            f"[{self.status_bateria}] (Total consumido: {energia_total:.2f}% | "
            f"previsto pior caso: {self.energia_prevista:.1f}%)"
        )
        print("=" * 74)

    def plotar_odometria(self, caminho_png="odometria_vs_real.png"):
        """Aula 15: crenca (odometria) x realidade (ground truth) e o erro ao longo dos passos."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        def xy(hist):                      # (linha, coluna) -> (x, y)
            return [p[1] for p in hist], [p[0] for p in hist]

        ax1.plot(*xy(self.hist_odom), "--", color="tab:blue", label="Odometria (crenca)")
        ax1.plot(*xy(self.hist_real_livre), ":", color="tab:orange", label="Real sem correcao (drift)")
        ax1.plot(*xy(self.hist_real_gps), "-", color="tab:red", linewidth=2, label="Real com GPS")
        ax1.scatter(*xy([self.base]), marker="s", s=90, color="navy", zorder=5, label="Base (A)")
        ax1.scatter(*xy([self.alvo]), marker="*", s=180, color="crimson", zorder=5, label="Alvo (B)")
        ax1.invert_yaxis()
        ax1.set_aspect("equal")
        ax1.set_xlabel("x (coluna)")
        ax1.set_ylabel("y (linha)")
        ax1.set_title("Trajetoria: crenca x realidade")
        ax1.legend(fontsize=8)

        ax2.plot(self.hist_erro_livre, ":", color="tab:orange", label="Sem correcao")
        ax2.plot(self.hist_erro_gps, "-", color="tab:red", label="Com GPS")
        ax2.axhline(LIMITE_ERRO_GPS, color="gray", linestyle="--", linewidth=1, label="Limite de correcao")
        ax2.set_xlabel("passo")
        ax2.set_ylabel("erro de posicao (blocos)")
        ax2.set_title("Drift acumulado x correcao por GPS")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(caminho_png, dpi=130)
        if EM_NOTEBOOK:
            plt.show()
        else:
            plt.close(fig)
        print(f"Grafico de odometria salvo em: {caminho_png}")


# ----------------------------------------------------------------------------
# TESTES AUTOMATICOS (python robo_agricola_final.py --testes)
# ----------------------------------------------------------------------------
def executar_testes():
    # Exercicio da Aula 10 (casos do professor)
    assert ler_sensor_1d([0, 0, 0, 1, 0, 0], 5) == 3
    assert ler_sensor_1d([0, 0, 0, 0, 0, 0], 4) == 4
    assert ler_sensor_1d([1, 0, 0, 0, 0, 0], 5) == 0
    # Limites do mapa contam como parede
    grade = [[0, 0], [0, 0]]
    assert ler_sensor_raycast(grade, (0, 0), (-1, 0), 3) == 0
    assert ler_sensor_raycast(grade, (0, 0), (0, 1), 3) == 1

    X, y = carregar_dados_treinamento()
    mapa = MAPA_LAVOURA

    def missao(praga=True, mapa_conhecido=None, mapa_real=None, **kw):
        leitura = [188, 13.0, 14.5] if praga else [120, 47.0, 81.0]
        robo = RoboAgricolaAutonomo(
            grid=mapa_conhecido or mapa, base=(0, 0), alvo=(7, 8), X_treino=X, y_treino=y,
            dados_alvo_sensor=leitura, grid_real=mapa_real, animar=False,
            gerar_grafico=False, **kw,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            robo.operar()
        return robo

    r = missao(praga=True)
    assert r.nome_estado == "Concluido" and r.pulverizou_alvo and r.posicao_atual == (0, 0)
    r = missao(praga=False)
    assert r.nome_estado == "Concluido" and not r.pulverizou_alvo
    r = missao(praga=True, mapa_real=MAPA_REAL_SURPRESA)
    assert r.nome_estado == "Concluido" and r.reflexos_ativados >= 1 and r.obstaculos_descobertos
    cercado = [linha[:] for linha in mapa]
    for rr, cc in ((6, 8), (8, 8), (7, 7), (7, 9)):
        cercado[rr][cc] = OBSTACULO
    r = missao(mapa_conhecido=cercado)
    assert r.nome_estado == "FalhaCritica" and r.distancia_ida == 0
    r = missao(bateria_inicial=40.0)
    assert r.nome_estado == "FalhaCritica" and r.distancia_ida == 0
    r = missao(praga=False, usar_ruido=False)
    assert r.erro_odometria_max < 1e-9
    print("Todos os testes passaram (sensor, praga, saudavel, obstaculo imprevisto, "
          "alvo cercado, bateria insuficiente, odometria sem ruido).")


# ----------------------------------------------------------------------------
# CENARIO
# ----------------------------------------------------------------------------
MAPA_LAVOURA = [
    [0, 0, 0, 0, 1, 2, 2, 2, 2, 0],
    [2, 2, 2, 0, 1, 2, 2, 2, 2, 0],
    [2, 2, 2, 0, 0, 0, 0, 2, 2, 0],
    [0, 0, 0, 2, 1, 1, 0, 2, 2, 0],
    [0, 1, 0, 2, 1, 1, 0, 0, 0, 0],
    [0, 1, 0, 2, 2, 2, 2, 1, 0, 2],
    [0, 0, 0, 0, 0, 2, 2, 1, 0, 2],
    [2, 2, 2, 1, 0, 0, 0, 0, 3, 2],
    [2, 2, 2, 1, 2, 2, 2, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 2, 2],
]

# Mundo real: o mapa conhecido + uma caminhonete parada que o robo NAO conhece
MAPA_REAL_SURPRESA = [linha[:] for linha in MAPA_LAVOURA]
MAPA_REAL_SURPRESA[4][8] = OBSTACULO


if __name__ == "__main__":
    if "--testes" in sys.argv:
        executar_testes()
        sys.exit(0)

    X_treino, y_treino = carregar_dados_treinamento()

    CENARIO_TESTE = "PRAGA"          # "PRAGA" ou "SAUDAVEL"
    leitura_simulada = [188, 13.0, 14.5] if CENARIO_TESTE == "PRAGA" else [120, 47.0, 81.0]

    robo = RoboAgricolaAutonomo(
        grid=MAPA_LAVOURA,                 # o que o robo sabe
        grid_real=MAPA_REAL_SURPRESA,      # o que existe de verdade (sensor revela)
        base=(0, 0),
        alvo=(7, 8),
        X_treino=X_treino,
        y_treino=y_treino,
        dados_alvo_sensor=leitura_simulada,
        seed=42,
    )

    robo.operar()
