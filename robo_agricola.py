"""
ROBO AGRICOLA AUTONOMO - TCA / UFJ  (versao 2: o mapa vem da FOTO da lavoura)

Como usar no Google Colab:
  1. Rode a celula. O Colab abre o botao "Escolher arquivos".
  2. Envie a imagem aerea da lavoura (PNG/JPG). Areas VERMELHAS = praga.
     (Cancelar o envio = usa o mapa padrao do professor, 10x10.)
  3. O robo transforma a foto em matriz, escolhe a garagem, planeja a rota
     e pulveriza. Trocou a imagem -> muda o mapa -> muda a rota.

Fora do Colab:  python robo_agricola_v2.py lavoura_1.png
Testes:         python robo_agricola_v2.py --testes

Onde cada parte vem das aulas:
  Aula 02  Arquitetura HIBRIDA: A* (deliberativo) + reflexo do sensor (reativo)
  Aula 03  Discretizacao: a foto (continua) vira celulas (discreto)
  Aula 04  Estado em variaveis tipadas e operadores relacionais
  Aula 05  Painel de controle do Agrobot (mesmo formato do notebook da aula)
  Aula 06  Grid Map / aplicacao NDVI: foto de drone -> matriz -> pulveriza so onde ha praga
  Aula 07  mapa[linha][coluna] e o "motor grafico" de texto [.] [#] [R] [X]
  Aula 09  Movimento de 1 celula por tick em 4 direcoes (N/S/L/O) + deslocamento vetorial
  Aula 10  Sensor ultrassonico por Raycasting (exercicio ler_sensor_1d)
  Aula 14  BFS x Busca Gulosa x A*
  Aula 15  Odometria com ruido, drift e correcao por GPS
"""
import io
import os
import sys
import time
import heapq
import math
import random
import contextlib
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from sklearn.ensemble import RandomForestClassifier

try:
    from IPython import get_ipython
    from IPython.display import display
    EM_NOTEBOOK = get_ipython() is not None
except ImportError:
    EM_NOTEBOOK = False

try:
    from PIL import Image
except ImportError:
    Image = None


# ============================================================================
# CONFIGURACAO (mude aqui)
# ============================================================================
NOME_ROBO: str = "Agrobot"
RESOLUCAO_GRID: int = 16              # celulas por lado quando o mapa vem de uma foto
ATIVAR_OBSTACULO_SURPRESA: bool = True  # caminhonete que NAO esta na foto (testa o reflexo)
RAIO_BARRA: int = 1                   # barra de pulverizacao cobre 3x3 celulas
SALVAR_GIF: bool = True               # salva a missao animada em missao_robo.gif

# ============================================================================
# CONSTANTES
# ============================================================================
LIVRE: int = 0
OBSTACULO: int = 1
LAVOURA: int = 2
ALVO: int = 3
PULVERIZADO: int = 4
TERRENO_PLANTADO = (LAVOURA, ALVO, PULVERIZADO)

DIRECOES = [(-1, 0), (1, 0), (0, 1), (0, -1)]
NOMES_DIRECAO = {(-1, 0): "Norte", (1, 0): "Sul", (0, 1): "Leste", (0, -1): "Oeste"}

RESERVA_MINIMA_BATERIA: float = 15.0   # planejamento (pre-voo)
RESERVA_EMERGENCIA: float = 10.0       # decisoes durante a missao
FATOR_BATERIA_LAVOURA: float = 1.20
CUSTO_BOMBA_TOTAL: float = 15.0       # % de bateria para esvaziar o tanque inteiro
ALCANCE_SENSOR: int = 2
MAX_REPLANEJAMENTOS: int = 8

LIMIAR_CONFIANCA: float = 70.0
N_LEITURAS_OPTICAS: int = 5
MAX_TENTATIVAS_IA: int = 3
LEITURA_SAUDAVEL = (120.0, 47.0, 81.0)
LEITURA_PRAGA = (188.0, 13.0, 14.5)

SIGMA_LIVRE: float = 0.06
SIGMA_LAVOURA: float = 0.15
VIES_SISTEMATICO: float = 0.02
GPS_INTERVALO: int = 10
LIMITE_ERRO_GPS: float = 0.35

CORES_GRID = {
    LIVRE: (0.91, 0.86, 0.75),
    OBSTACULO: (0.29, 0.30, 0.32),
    LAVOURA: (0.24, 0.62, 0.33),
    ALVO: (0.93, 0.33, 0.13),
    PULVERIZADO: (0.10, 0.68, 0.78),
}
NOMES_CELULA = {LIVRE: "Estrada (0)", OBSTACULO: "Obstaculo (1)", LAVOURA: "Lavoura (2)",
                ALVO: "Praga (3)", PULVERIZADO: "Pulverizado (4)"}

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


# ============================================================================
# DA FOTO PARA A MATRIZ (Aulas 03 e 06)
# ============================================================================
def carregar_imagem(caminho):
    img = plt.imread(caminho)
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return np.clip(img[..., :3], 0.0, 1.0)


def mascaras_de_cor(img):
    """Classifica cada pixel pela cor (HSV)."""
    hsv = mcolors.rgb_to_hsv(img)
    h, s, v = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
    praga = ((h < 22) | (h > 335)) & (s > 0.45) & (v > 0.35)          # vermelho/laranja
    pedra = (s < 0.16) & (v < 0.55)                                    # cinza escuro
    agua = (h > 185) & (h < 255) & (s > 0.30) & (v < 0.65)             # azul
    estrada = (h > 25) & (h < 60) & (s < 0.30) & (v > 0.86)            # bege claro
    return praga, pedra | agua, estrada


def imagem_para_grid(img, n):
    """Corta a foto em n x n celulas e decide o que existe em cada uma.
    Retorna (grid, fracao_praga) - fracao_praga[l][c] = % de pixels vermelhos."""
    altura, largura = img.shape[:2]
    praga, obst, estrada = mascaras_de_cor(img)
    grid = [[LAVOURA] * n for _ in range(n)]
    fracao = np.zeros((n, n))
    for l in range(n):
        for c in range(n):
            fatia = (slice(l * altura // n, (l + 1) * altura // n),
                     slice(c * largura // n, (c + 1) * largura // n))
            f_obst, f_praga, f_estrada = obst[fatia].mean(), praga[fatia].mean(), estrada[fatia].mean()
            fracao[l, c] = f_praga
            if f_obst > 0.10:          # basta um pedaco de pedra para bloquear (aliasing, Aula 03)
                grid[l][c] = OBSTACULO
            elif f_praga > 0.30:
                grid[l][c] = ALVO
            elif f_estrada > 0.30:
                grid[l][c] = LIVRE
    return grid, fracao


def desenhar_fazenda_sintetica(grid, px=64, seed=7):
    """Gera uma 'foto aerea' a partir de uma matriz (usada no mapa padrao do professor)."""
    rng = np.random.default_rng(seed)
    n_l, n_c = len(grid), len(grid[0])
    img = np.zeros((n_l * px, n_c * px, 3))
    yy, xx = np.mgrid[0:px, 0:px]
    fileiras = (np.abs(((xx + 0.5) % 11) - 5.5) < 2.8)
    folhas = fileiras & (((yy + (xx // 11) * 3) % 9) < 7)
    for l in range(n_l):
        for c in range(n_c):
            tipo = grid[l][c]
            bloco = np.ones((px, px, 3)) * np.array([0.90, 0.85, 0.74])
            bloco += rng.normal(0, 0.012, (px, px, 1))
            if tipo in (LAVOURA, ALVO, PULVERIZADO, OBSTACULO):
                bloco[:] = np.array([0.84, 0.78, 0.62]) + rng.normal(0, 0.01, (px, px, 1))
                cor = np.array([0.20, 0.66, 0.36]) if tipo != ALVO else np.array([0.93, 0.32, 0.10])
                bloco[folhas] = cor + rng.normal(0, 0.03, (folhas.sum(), 1))
            if tipo == OBSTACULO:
                for (cy, cx, r) in ((0.45, 0.45, 0.30), (0.68, 0.70, 0.17), (0.75, 0.25, 0.10)):
                    d = np.hypot(yy / px - cy, xx / px - cx)
                    bloco[d < r] = np.array([0.30, 0.31, 0.33])
                    bloco[(d < r) & (yy / px < cy - r * 0.3)] = np.array([0.42, 0.43, 0.45])
            img[l * px:(l + 1) * px, c * px:(c + 1) * px] = bloco
    return np.clip(img, 0, 1)


def reduzir_imagem(img, lado_max=720):
    passo = max(1, int(math.ceil(max(img.shape[:2]) / lado_max)))
    return img[::passo, ::passo]


# ============================================================================
# SENSORES (Aula 10) - Raycasting
# ============================================================================
def ler_sensor_1d(corredor, alcance_maximo):
    distancia = 0
    for celula in corredor:
        if distancia >= alcance_maximo:
            break
        if celula == OBSTACULO:
            break
        distancia += 1
    return distancia


def ler_sensor_raycast(grid, posicao, direcao, alcance_maximo):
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


# ============================================================================
# PLANEJAMENTO DE BUSCA (Aula 14) - funcao pura, usada pelo robo e pelo cenario
# ============================================================================
def custo_terreno(celula):
    return 3 if celula in TERRENO_PLANTADO else 1


def buscar_rota(grid, origem, destino, algoritmo="astar"):
    """Retorna (caminho, nos_expandidos, custo). algoritmo: bfs | guloso | astar."""
    linhas, colunas = len(grid), len(grid[0])

    def heuristica(ponto):
        manhattan = abs(ponto[0] - destino[0]) + abs(ponto[1] - destino[1])
        if algoritmo != "astar":
            return manhattan
        dx1, dy1 = ponto[0] - destino[0], ponto[1] - destino[1]
        dx2, dy2 = origem[0] - destino[0], origem[1] - destino[1]
        return manhattan + abs(dx1 * dy2 - dx2 * dy1) * 0.001   # desempate: prefere a reta origem->destino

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
            return caminho, expandidos, sum(custo_terreno(grid[r][c]) for r, c in caminho)
        for dr, dc in DIRECOES:
            nr, nc = atual[0] + dr, atual[1] + dc
            if not (0 <= nr < linhas and 0 <= nc < colunas):
                continue
            celula = grid[nr][nc]
            if celula == OBSTACULO:
                continue
            vizinho = (nr, nc)
            novo_g = custo_g[atual] + (1 if algoritmo == "bfs" else custo_terreno(celula))
            if algoritmo == "guloso":
                if vizinho in custo_g:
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


def escolher_base(grid):
    """Garagem = celula de estrada no canto oposto a praga (de onde se alcanca a praga)."""
    n_l, n_c = len(grid), len(grid[0])
    pragas = [(l, c) for l in range(n_l) for c in range(n_c) if grid[l][c] == ALVO]
    if not pragas:
        return None
    ml = sum(p[0] for p in pragas) / len(pragas)
    mc_ = sum(p[1] for p in pragas) / len(pragas)
    canto = (0 if ml >= n_l / 2 else n_l - 1, 0 if mc_ >= n_c / 2 else n_c - 1)
    candidatos = [(l, c) for l in range(n_l) for c in range(n_c) if grid[l][c] == LIVRE]
    if not candidatos:
        candidatos = [(l, c) for l in range(n_l) for c in range(n_c) if grid[l][c] == LAVOURA]
    candidatos.sort(key=lambda p: (abs(p[0] - canto[0]) + abs(p[1] - canto[1]), p))
    for cand in candidatos:
        if buscar_rota(grid, cand, pragas[0])[0] is not None:
            return cand
    return None


def posicionar_surpresa(grid, base, destino):
    """Coloca a caminhonete no meio da rota planejada, num ponto que tenha desvio."""
    rota, _, _ = buscar_rota(grid, base, destino)
    if not rota or len(rota) < 6:
        return None
    meio = len(rota) // 2
    ordem = sorted(range(2, len(rota) - 2), key=lambda i: (abs(i - meio), i))
    for i in ordem:
        l, c = rota[i]
        if grid[l][c] != LIVRE and any(grid[a][b] == LIVRE for a, b in rota[2:-2]):
            continue
        teste = [linha[:] for linha in grid]
        teste[l][c] = OBSTACULO
        if buscar_rota(teste, base, destino)[0] and buscar_rota(teste, destino, base)[0]:
            return (l, c)
    return None


# ============================================================================
# MAQUINA DE ESTADOS (padrao State)
# ============================================================================
class EstadoMissao(ABC):
    @abstractmethod
    def executar(self, robo):
        pass


class VerificandoMissao(EstadoMissao):
    """Pre-voo: planeja as paradas e so sai se a bateria cobrir ida, pulverizacao e volta."""

    def executar(self, robo):
        robo.registrar_log("Pre-voo: planejando paradas e energia...")
        robo.planejar_paradas()
        if not robo.paradas:
            robo.mudar_estado(FalhaCritica("Nenhuma area de praga alcancavel no mapa"))
            return
        total = len(robo.paradas)
        while robo.paradas:
            previsto = robo.estimar_energia_missao(robo.paradas)
            if robo.porcentagem_bateria - previsto >= RESERVA_MINIMA_BATERIA:
                break
            robo.paradas.pop()
        if not robo.paradas:
            robo.mudar_estado(FalhaCritica("Missao inviavel: bateria nao cobre nem uma parada"))
            return
        robo.energia_prevista = robo.estimar_energia_missao(robo.paradas)
        cobertas = sum(len(robo.cobertura[p]) for p in robo.paradas)
        print(
            f"[PRE-VOO] {len(robo.paradas)}/{total} parada(s) | cobre {cobertas}/{len(robo.celulas_praga)} "
            f"celulas com praga | energia prevista {robo.energia_prevista:.1f}% | "
            f"bateria {robo.porcentagem_bateria:.1f}% (reserva {RESERVA_MINIMA_BATERIA:.0f}%)"
        )
        robo.registrar_log(f"Plano: {len(robo.paradas)} parada(s), {cobertas} celulas")
        robo.proxima_parada()
        robo.mudar_estado(IndoParaAlvo())


class IndoParaAlvo(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log(f"A* ate parada {robo.indice_parada + 1}: {robo.alvo}")
        rota = robo.calcular_rota_astar(robo.posicao_atual, robo.alvo)
        if rota is None:
            robo.registrar_log(f"Parada {robo.alvo} ficou inacessivel, pulando")
            robo.seguir_ou_voltar()
            return
        robo.rota_planejada = rota
        status = robo.navegar_rota(rota, fase="IDA")
        if status == "OK":
            robo.registrar_log(f"Chegou na parada {robo.indice_parada + 1} | Bat {robo.porcentagem_bateria:.1f}%")
            robo.mudar_estado(AnalisandoPlanta())
        elif status == "BLOQUEADO":
            robo.replanejar()
        elif status == "ABORTAR":
            robo.mudar_estado(RetornandoBase())


class AnalisandoPlanta(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log("Camera: analisando plantas da barra...")
        robo.renderizar_simulacao(pausa=0.25)
        predicao, confianca = 0, 0.0
        for tentativa in range(1, MAX_TENTATIVAS_IA + 1):
            leituras = robo.ler_sensor_optico(N_LEITURAS_OPTICAS)
            probas = robo.modelo_ml.predict_proba(leituras).mean(axis=0)
            predicao = int(np.argmax(probas))
            confianca = float(probas[predicao]) * 100.0
            if confianca >= LIMIAR_CONFIANCA:
                break
            robo.registrar_log(f"IA incerta ({confianca:.0f}%) - releitura {tentativa}")

        if confianca < LIMIAR_CONFIANCA:
            robo.diagnostico_ia = f"INCONCLUSIVO ({confianca:.0f}%) -> PRESERVAR"
            robo.registrar_log("IA inconclusiva: nao pulveriza (precaucao)")
            robo.renderizar_simulacao(pausa=0.3)
            robo.seguir_ou_voltar()
        elif predicao == 1:
            robo.diagnostico_ia = f"PRAGA ({confianca:.0f}%) -> PULVERIZAR"
            robo.registrar_log(f"IA: PRAGA ({confianca:.0f}%)")
            robo.renderizar_simulacao(pausa=0.3)
            robo.mudar_estado(Pulverizando())
        else:
            robo.diagnostico_ia = f"SAUDAVEL ({confianca:.0f}%) -> PRESERVAR"
            robo.registrar_log(f"IA: SAUDAVEL ({confianca:.0f}%)")
            robo.renderizar_simulacao(pausa=0.3)
            robo.seguir_ou_voltar()


class Pulverizando(EstadoMissao):
    def executar(self, robo):
        celulas = robo.cobertura[robo.alvo]
        custo = CUSTO_BOMBA_TOTAL * len(celulas) / len(robo.celulas_praga)
        if not robo.consumir_bateria(custo):
            robo.mudar_estado(FalhaCritica("Bateria insuficiente para acionar a bomba"))
            return
        robo.energia_gasta_pulverizacao += custo
        litros = robo.capacidade_tanque_l * len(celulas) / len(robo.celulas_praga)
        for i, (r, c) in enumerate(celulas, start=1):
            parte = min(robo.litros_tanque, litros / len(celulas))
            robo.litros_tanque = round(robo.litros_tanque - parte, 4)
            robo.litros_aplicados = round(robo.litros_aplicados + parte, 4)
            robo.grid[r][c] = PULVERIZADO
            robo.grid_real[r][c] = PULVERIZADO
            robo.celulas_pulverizadas.append((r, c))
            print(
                f"[PULVERIZACAO {i}/{len(celulas)}] celula {(r, c)} | "
                f"Aplicado: {robo.porcentagem_pulverizacao:5.1f}% ({robo.litros_aplicados:.1f}L) | "
                f"Tanque: {robo.porcentagem_tanque:5.1f}% | Bateria: {robo.porcentagem_bateria:.1f}%"
            )
            robo.renderizar_simulacao(pausa=0.10)
        robo.pulverizou_alvo = True
        robo.registrar_log(
            f"Pulverizou {len(celulas)} celula(s) | Total {robo.porcentagem_pulverizacao:.0f}%"
        )
        robo.seguir_ou_voltar()


class RetornandoBase(EstadoMissao):
    def executar(self, robo):
        robo.registrar_log(
            f"Voltando a garagem ({robo.peso_total_kg:.0f}kg) | Bat {robo.porcentagem_bateria:.1f}%"
        )
        rota = robo.calcular_rota_astar(robo.posicao_atual, robo.base)
        if not rota:
            if robo.posicao_atual == robo.base:
                robo.mudar_estado(Concluido())
            else:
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
            robo.registrar_log(f"MISSAO ABORTADA - retorno seguro. Bat {robo.porcentagem_bateria:.1f}%")
        else:
            robo.registrar_log(
                f"MISSAO CONCLUIDA! Bat {robo.porcentagem_bateria:.1f}% | Pulv {robo.porcentagem_pulverizacao:.0f}%"
            )
        robo.status_motor = False
        robo.rota_planejada = []
        robo.renderizar_simulacao(pausa=0.6)
        robo.ativo = False


class FalhaCritica(EstadoMissao):
    def __init__(self, motivo=""):
        self.motivo = motivo

    def executar(self, robo):
        robo.motivo_falha = self.motivo
        robo.status_motor = False
        robo.registrar_log(f"FALHA CRITICA! {self.motivo}")
        robo.renderizar_simulacao(pausa=0.6)
        robo.ativo = False


# ============================================================================
# ROBO
# ============================================================================
class RoboAgricolaAutonomo:
    def __init__(self, grid, base, X_treino, y_treino, fracao_praga=None, imagem=None,
                 grid_real=None, animar=True, salvar_gif=False, gerar_grafico=True, seed=42,
                 usar_ruido=True, bateria_inicial=100.0, forcar_cenario=None):
        self.grid = [linha[:] for linha in grid]
        self.grid_real = [linha[:] for linha in (grid_real if grid_real is not None else grid)]
        self.linhas = len(self.grid)
        self.colunas = len(self.grid[0])
        self.base = base
        self.posicao_atual = base
        self.celulas_praga = [(l, c) for l in range(self.linhas) for c in range(self.colunas)
                              if self.grid[l][c] == ALVO]
        self.fracao_praga = (np.array(fracao_praga) if fracao_praga is not None
                             else np.array([[1.0 if v == ALVO else 0.0 for v in linha] for linha in self.grid]))
        self.forcar_cenario = forcar_cenario
        self.imagem = reduzir_imagem(imagem) if imagem is not None else desenhar_fazenda_sintetica(self.grid_real)
        self.obstaculos_surpresa = [(l, c) for l in range(self.linhas) for c in range(self.colunas)
                                    if self.grid_real[l][c] == OBSTACULO and self.grid[l][c] != OBSTACULO]

        self.animar = animar
        self.salvar_gif = salvar_gif and Image is not None
        self.gerar_grafico = gerar_grafico
        self.usar_ruido = usar_ruido
        self.rng = random.Random(seed)

        # Aula 05: o mesmo "painel" do notebook
        self.nome_robo = NOME_ROBO
        self.status_motor = False

        # Celula menor -> menos energia por celula (Aula 03: tamanho da celula)
        self.escala_celula = 10.0 / max(self.linhas, self.colunas)
        self.capacidade_bateria = 100.0
        self.carga_bateria = float(bateria_inicial)
        self.peso_chassi_kg = 30.0
        self.capacidade_tanque_l = 20.0
        self.litros_tanque = 20.0
        self.litros_aplicados = 0.0
        self.alcance_sensor = ALCANCE_SENSOR

        self.velocidade_base_bps = 2.0
        self.aceleracao_reta_bps2 = 1.2
        self.velocidade_max_ida_bps = 5.0
        self.velocidade_max_volta_bps = 4.0
        self.velocidade_atual_bps = 0.0
        self.direcao_atual = (0, 1)

        self.distancia_ida = 0
        self.distancia_volta = 0
        self.tempo_simulado_ida = 0.0
        self.tempo_simulado_volta = 0.0
        self.energia_gasta_ida = 0.0
        self.energia_gasta_pulverizacao = 0.0
        self.energia_gasta_volta = 0.0
        self.energia_prevista = 0.0
        self.pulverizou_alvo = False
        self.missao_abortada = False
        self.motivo_falha = ""
        self.diagnostico_ia = "Aguardando chegada ao alvo..."

        self.paradas = []
        self.cobertura = {}
        self.indice_parada = -1
        self.alvo = base
        self.celulas_pulverizadas = []

        self.reflexos_ativados = 0
        self.replanejamentos = 0
        self.obstaculos_descobertos = []
        self.ultimo_raio = None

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
        self.frames = []
        self._handle = None

        self.ativo = True
        self.estado_atual = VerificandoMissao()
        self.modelo_ml = self._treinar_modelo(X_treino, y_treino)

        if self.animar or self.salvar_gif:
            self._montar_figura()

    # ---------------- propriedades ----------------
    @property
    def porcentagem_bateria(self):
        return round(max(0.0, min(100.0, self.carga_bateria / self.capacidade_bateria * 100.0)), 2)

    @property
    def porcentagem_tanque(self):
        return round(max(0.0, min(100.0, self.litros_tanque / self.capacidade_tanque_l * 100.0)), 2)

    @property
    def porcentagem_pulverizacao(self):
        return round(max(0.0, min(100.0, self.litros_aplicados / self.capacidade_tanque_l * 100.0)), 2)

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
        return (1.5 + self.litros_tanque * 0.05) * self.escala_celula

    @property
    def nome_estado(self):
        return self.estado_atual.__class__.__name__

    def consumir_bateria(self, percentual_gasto):
        if self.porcentagem_bateria < round(percentual_gasto, 4):
            self.carga_bateria = 0.0
            return False
        self.carga_bateria = max(0.0, round(self.carga_bateria - percentual_gasto, 4))
        return True

    def _treinar_modelo(self, X, y):
        modelo = RandomForestClassifier(n_estimators=20, random_state=42)
        modelo.fit(X, y)
        self.registrar_log(f"IA treinada | Bateria inicial: {self.porcentagem_bateria:.1f}%")
        return modelo

    def mudar_estado(self, novo_estado):
        self.estado_atual = novo_estado

    def registrar_log(self, mensagem):
        self.logs.append(f"• {mensagem}")
        if len(self.logs) > 6:
            self.logs.pop(0)

    # ---------------- planejamento de cobertura ----------------
    def planejar_paradas(self):
        """Escolhe onde parar: cada parada cobre as celulas de praga ao alcance da barra
        (cobertura gulosa) e as paradas sao visitadas da mais proxima para a mais distante."""
        restantes = set(self.celulas_praga)

        def alcance(p):
            return {(l, c) for (l, c) in restantes
                    if abs(l - p[0]) <= RAIO_BARRA and abs(c - p[1]) <= RAIO_BARRA}

        candidatos = {(l + dl, c + dc) for (l, c) in self.celulas_praga
                      for dl in range(-RAIO_BARRA, RAIO_BARRA + 1)
                      for dc in range(-RAIO_BARRA, RAIO_BARRA + 1)
                      if 0 <= l + dl < self.linhas and 0 <= c + dc < self.colunas
                      and self.grid[l + dl][c + dc] != OBSTACULO}
        candidatos = {p for p in candidatos if self.calcular_rota_astar(self.base, p) is not None
                      or p == self.base}
        escolhidas = []
        while restantes and candidatos:
            melhor = max(candidatos, key=lambda p: (len(alcance(p)), -abs(p[0] - self.base[0]) - abs(p[1] - self.base[1])))
            cobre = alcance(melhor)
            if not cobre:
                break
            self.cobertura[melhor] = sorted(cobre)
            escolhidas.append(melhor)
            restantes -= cobre
            candidatos.discard(melhor)

        ordem, atual = [], self.base       # vizinho mais proximo (custo real do A*)
        while escolhidas:
            custos = []
            for p in escolhidas:
                _, _, custo = buscar_rota(self.grid, atual, p)
                custos.append((custo if custo is not None else 10 ** 9, p))
            _, prox = min(custos)
            ordem.append(prox)
            escolhidas.remove(prox)
            atual = prox
        self.paradas = ordem

    def estimar_energia_missao(self, paradas):
        energia, atual, litros = 0.0, self.base, self.litros_tanque
        for p in paradas:
            rota = self.calcular_rota_astar(atual, p) or []
            energia += self.estimar_energia_rota(rota, litros)
            n = len(self.cobertura[p])
            energia += CUSTO_BOMBA_TOTAL * n / len(self.celulas_praga)
            litros -= self.capacidade_tanque_l * n / len(self.celulas_praga)
            atual = p
        rota = self.calcular_rota_astar(atual, self.base) or []
        return energia + self.estimar_energia_rota(rota, max(litros, 0.0))

    def proxima_parada(self):
        self.indice_parada += 1
        if self.indice_parada < len(self.paradas):
            self.alvo = self.paradas[self.indice_parada]
            return True
        return False

    def seguir_ou_voltar(self):
        """Depois de uma parada: vai para a proxima se a bateria garantir a volta."""
        while self.proxima_parada():
            ida = self.calcular_rota_astar(self.posicao_atual, self.alvo) or []
            volta = self.calcular_rota_astar(self.alvo, self.base) or []
            n = len(self.cobertura[self.alvo])
            litros_depois = max(0.0, self.litros_tanque - self.capacidade_tanque_l * n / len(self.celulas_praga))
            custo = (self.estimar_energia_rota(ida, self.litros_tanque)
                     + CUSTO_BOMBA_TOTAL * n / len(self.celulas_praga)
                     + self.estimar_energia_rota(volta, litros_depois))   # volta mais leve
            if ida and self.porcentagem_bateria - custo >= RESERVA_EMERGENCIA:
                self.mudar_estado(IndoParaAlvo())
                return
            self.registrar_log(f"Pulando parada {self.alvo}: bateria nao garante a volta")
            self.missao_abortada = True
        self.mudar_estado(RetornandoBase())

    # ---------------- sensores ----------------
    def ler_sensor_optico(self, n):
        """Leituras da camera nas plantas da barra. Quanto mais vermelho na foto,
        mais as leituras se parecem com as de uma planta com praga."""
        celulas = self.cobertura.get(self.alvo, [self.alvo])
        f = float(np.mean([self.fracao_praga[l][c] for l, c in celulas]))
        t = min(1.0, max(0.0, (f - 0.10) / 0.40))
        if self.forcar_cenario == "PRAGA":
            t = 1.0
        elif self.forcar_cenario == "SAUDAVEL":
            t = 0.0
        base = [s + t * (p - s) for s, p in zip(LEITURA_SAUDAVEL, LEITURA_PRAGA)]
        sigmas = (4.0, 1.0, 1.5)
        linhas = []
        for _ in range(n):
            if self.usar_ruido:
                linhas.append([max(0.1, self.rng.gauss(v, s)) for v, s in zip(base, sigmas)])
            else:
                linhas.append(list(base))
        return pd.DataFrame(linhas, columns=["intensidade_verde", "area_foliar_cm2", "altura_cm"])

    def varrer_sensor(self, direcao):
        """Ultrassom le o mundo REAL e escreve o que achou no mapa CONHECIDO."""
        dist = ler_sensor_raycast(self.grid_real, self.posicao_atual, direcao, self.alcance_sensor)
        self.ultimo_raio = (self.posicao_atual, direcao, dist)
        if dist < self.alcance_sensor:
            r = self.posicao_atual[0] + direcao[0] * (dist + 1)
            c = self.posicao_atual[1] + direcao[1] * (dist + 1)
            if 0 <= r < self.linhas and 0 <= c < self.colunas and self.grid[r][c] != OBSTACULO:
                self.grid[r][c] = OBSTACULO
                self.obstaculos_descobertos.append((r, c))
                self.registrar_log(f"SENSOR: obstaculo novo em {(r, c)}!")
                print(f"[SENSOR] Obstaculo que NAO estava na foto detectado em {(r, c)} (dist. {dist + 1})")
        return dist

    # ---------------- ciclo principal ----------------
    def operar(self):
        print("=" * 78)
        print(f"INICIANDO MISSAO | Garagem: {self.base} | Grid {self.linhas}x{self.colunas} | "
              f"{len(self.celulas_praga)} celula(s) com praga")
        print("=" * 78)
        self.imprimir_painel_controle()
        print("\nVISAO DA MAQUINA (Aula 07) - mapa conhecido:")
        self.imprimir_mapa_texto()
        self.status_motor = True
        if self.celulas_praga:
            self.comparar_algoritmos()
        self.renderizar_simulacao(pausa=0.4)
        while self.ativo:
            self.estado_atual.executar(self)
        print("\nVISAO DA MAQUINA no fim da missao:")
        self.imprimir_mapa_texto()
        self.imprimir_painel_controle()
        self.imprimir_relatorio_final()
        if self.salvar_gif and self.frames:
            self.exportar_gif()
        if self.gerar_grafico:
            self.plotar_odometria()
        if self.animar and not EM_NOTEBOOK:
            plt.ioff()
            plt.show()

    def replanejar(self):
        self.replanejamentos += 1
        if self.replanejamentos > MAX_REPLANEJAMENTOS:
            self.mudar_estado(FalhaCritica("Excesso de replanejamentos"))
        else:
            self.registrar_log(f"Reflexo -> A*: replanejando ({self.replanejamentos})")

    def calcular_rota_astar(self, origem, destino):
        if origem == destino:
            return []
        return buscar_rota(self.grid, origem, destino, "astar")[0]

    def estimar_energia_rota(self, rota, litros):
        consumo = (1.5 + litros * 0.05) * self.escala_celula
        return sum(consumo * (FATOR_BATERIA_LAVOURA if self.grid[r][c] in TERRENO_PLANTADO else 1.0)
                   for r, c in rota)

    def comparar_algoritmos(self):
        destino = self.paradas[0] if self.paradas else self.celulas_praga[0]
        if not self.paradas:
            self.planejar_paradas()
            destino = self.paradas[0] if self.paradas else destino
            self.paradas, self.cobertura = [], {}
        print(f"\nCOMPARATIVO DE BUSCA (Aula 14) - Garagem {self.base} -> 1a parada {destino}")
        print(f"{'Algoritmo':<14}{'Passos':>7}{'Custo terreno':>15}{'Energia':>10}{'Nos expandidos':>16}{'Tempo (us)':>12}")
        print("-" * 74)
        for nome, rotulo in (("bfs", "Largura/BFS"), ("guloso", "Gulosa"), ("astar", "A*")):
            t0 = time.perf_counter()
            caminho, expandidos, custo = buscar_rota(self.grid, self.base, destino, nome)
            dt = (time.perf_counter() - t0) * 1e6
            if caminho is None:
                print(f"{rotulo:<14}{'sem rota':>7}")
                continue
            energia = self.estimar_energia_rota(caminho, self.litros_tanque)
            print(f"{rotulo:<14}{len(caminho):>7}{custo:>15}{energia:>9.1f}%{expandidos:>16}{dt:>12.0f}")
        print("-" * 74 + "\n")

    # ---------------- odometria (Aula 15) ----------------
    def atualizar_odometria(self, direcao, terreno):
        dr, dc = direcao
        self.odom[0] += dr
        self.odom[1] += dc
        sigma = SIGMA_LAVOURA if terreno in TERRENO_PLANTADO else SIGMA_LIVRE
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
            ruido = (lambda: self.rng.gauss(0, 0.02)) if self.usar_ruido else (lambda: 0.0)
            self.real_gps = [self.odom[0] + ruido(), self.odom[1] + ruido()]
            self.correcoes_gps += 1
            self.passos_desde_gps = 0

    # ---------------- navegacao: 1 celula por tick ----------------
    def bateria_garante_volta(self, passo, gasto_passo):
        rota = self.calcular_rota_astar(passo, self.base)
        if rota is None:
            return True     # deixa o replanejamento decidir
        volta = self.estimar_energia_rota(rota, self.litros_tanque)
        return self.porcentagem_bateria - gasto_passo - volta >= RESERVA_EMERGENCIA

    def navegar_rota(self, rota, fase="IDA"):
        """Retorna 'OK', 'BLOQUEADO' (reflexo), 'ABORTAR' (bateria) ou 'FALHA'."""
        direcao_anterior = None
        vel_teto = self.velocidade_max_ida_bps if fase == "IDA" else self.velocidade_max_volta_bps
        total_passos = len(rota)
        resultado = "OK"
        if fase == "VOLTA" and not self.historico_volta:
            self.historico_volta.append(self.posicao_atual)

        for indice, passo in enumerate(rota, start=1):
            direcao_atual = (passo[0] - self.posicao_atual[0], passo[1] - self.posicao_atual[1])
            self.direcao_atual = direcao_atual

            # REFLEXO (camada reativa): o sensor tem prioridade sobre o plano
            self.varrer_sensor(direcao_atual)
            a_frente = rota[indice - 1: indice - 1 + self.alcance_sensor]
            if any(self.grid[r][c] == OBSTACULO for r, c in a_frente):
                self.reflexos_ativados += 1
                self.velocidade_atual_bps = 0.0
                self.registrar_log("REFLEXO: freio! rota bloqueada")
                print(f"[REFLEXO] Freio acionado em {self.posicao_atual}: rota bloqueada, recalculando A*...")
                self.renderizar_simulacao(pausa=0.5)
                resultado = "BLOQUEADO"
                break

            terreno = self.grid[passo[0]][passo[1]]
            gasto_passo = self.consumo_por_bloco * (FATOR_BATERIA_LAVOURA if terreno in TERRENO_PLANTADO else 1.0)

            if fase == "IDA" and not self.bateria_garante_volta(passo, gasto_passo):
                self.missao_abortada = True
                self.registrar_log("Bateria so garante a volta: abortando")
                print("[ABORTAR] Bateria nao cobre seguir + voltar. Retornando a garagem.")
                resultado = "ABORTAR"
                break

            if not self.consumir_bateria(gasto_passo):
                self.mudar_estado(FalhaCritica("Bateria esgotada durante o deslocamento"))
                resultado = "FALHA"
                break

            if direcao_atual == direcao_anterior and terreno not in TERRENO_PLANTADO:
                self.velocidade_atual_bps = min(vel_teto, self.velocidade_atual_bps + self.aceleracao_reta_bps2)
            else:
                self.velocidade_atual_bps = self.velocidade_base_bps
            dt_passo = 1.0 / self.velocidade_atual_bps

            # Aula 09: P_final = P_inicial + v * dt  (1 celula por tick)
            self.posicao_atual = passo
            direcao_anterior = direcao_atual
            self.contagem_direcoes[NOMES_DIRECAO[direcao_atual]] += 1
            self.atualizar_odometria(direcao_atual, terreno)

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
                f"[{fase:<5} {indice:02d}/{total_passos:02d}] {NOMES_DIRECAO[direcao_atual]:<6} "
                f"(x={passo[1]:>2}, y={passo[0]:>2}) | {self.velocidade_atual_bps:.1f} bl/s | "
                f"t={tempo_acumulado:5.2f}s | Bat {self.porcentagem_bateria:5.1f}% (-{gasto_passo:.2f}) | "
                f"Pulv {self.porcentagem_pulverizacao:5.1f}% | Erro odom {self.erro_odometria:.2f}"
            )
            # Renderiza TODO passo: o robo anda 1 celula por quadro
            self.renderizar_simulacao(pausa=max(0.05, dt_passo * 0.25))

        self.velocidade_atual_bps = 0.0
        return resultado

    # ---------------- saidas de texto (Aulas 05 e 07) ----------------
    def imprimir_painel_controle(self):
        print(f"--- PAINEL DE CONTROLE: {self.nome_robo} ---")
        print(f"Posicao atual (x,y): [{self.posicao_atual[1]}, {self.posicao_atual[0]}]")
        print(f"Nivel de bateria: {self.porcentagem_bateria} %")
        print(f"Tanque de pulverizacao: {self.litros_tanque:.1f} litros")
        print(f"Motor esta ligado? {self.status_motor}")
        print("-------------------------------")

    def imprimir_mapa_texto(self):
        simbolos = {LIVRE: "[.]", OBSTACULO: "[#]", LAVOURA: "[~]", ALVO: "[X]", PULVERIZADO: "[*]"}
        print("    " + "".join(f"{c:^3}" for c in range(self.colunas)))
        for l, linha in enumerate(self.grid):
            linha_visual = f"{l:>3} "
            for c, celula in enumerate(linha):
                if (l, c) == self.posicao_atual:
                    linha_visual += "[R]"
                elif (l, c) == self.base:
                    linha_visual += "[A]"
                else:
                    linha_visual += simbolos.get(celula, "[?]")
            print(linha_visual)
        print("Legenda: [.] estrada  [~] lavoura  [#] obstaculo  [X] praga  [*] pulverizado  [A] garagem  [R] robo")

    # ---------------- visualizacao ----------------
    def _montar_figura(self):
        n_l, n_c = self.linhas, self.colunas
        ext = (-0.5, n_c - 0.5, n_l - 0.5, -0.5)
        fundo = "#f5f1e8"
        if self.animar and not EM_NOTEBOOK:
            plt.ion()
        self.fig = plt.figure(figsize=(17.5, 7.0), facecolor=fundo)
        gs = self.fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.10,
                                   left=0.02, right=0.99, top=0.89, bottom=0.15)
        ax_f = self.fig.add_subplot(gs[0])
        ax_m = self.fig.add_subplot(gs[1])
        ax_p = self.fig.add_subplot(gs[2])
        self.ax_foto, self.ax_matriz, self.ax_painel = ax_f, ax_m, ax_p
        self.fig.suptitle(f"{self.nome_robo} - Pulverizacao autonoma de precisao",
                          fontsize=15, fontweight="bold", color="#2b3a2e", y=0.975)

        # --- Painel 1: o mundo fisico (foto) ---
        ax_f.imshow(self.imagem, extent=ext, interpolation="bilinear", zorder=0)
        for k in range(n_c + 1):
            ax_f.axvline(k - 0.5, color="white", lw=0.5, alpha=0.30, zorder=1)
        for k in range(n_l + 1):
            ax_f.axhline(k - 0.5, color="white", lw=0.5, alpha=0.30, zorder=1)
        for (l, c) in self.celulas_praga:
            ax_f.add_patch(mpatches.Rectangle((c - 0.5, l - 0.5), 1, 1, fill=False, ec="#ffefe6",
                                              lw=0.9, ls=(0, (2, 2)), zorder=2))
        for (l, c) in self.obstaculos_surpresa:          # a caminhonete existe no mundo real
            ax_f.add_patch(mpatches.FancyBboxPatch((c - 0.36, l - 0.24), 0.72, 0.48,
                                                   boxstyle="round,pad=0.02", fc="#b23a2e", ec="black", lw=1.2, zorder=6))
            ax_f.add_patch(mpatches.Rectangle((c + 0.10, l - 0.20), 0.22, 0.40, fc="#d9e6ee", ec="black", lw=0.8, zorder=7))
            ax_f.text(c, l + 0.55, "caminhonete", ha="center", va="top", fontsize=7, color="white",
                      fontweight="bold", zorder=7,
                      bbox=dict(boxstyle="round,pad=0.15", fc="#00000088", ec="none"))
        self.overlay_foto = ax_f.imshow(np.zeros((n_l, n_c, 4)), extent=ext, interpolation="nearest", zorder=3)
        self.ln_plan_f, = ax_f.plot([], [], ls=":", lw=2.0, color="white", alpha=0.95, zorder=4)
        self.ln_ida_f, = ax_f.plot([], [], ls="--", lw=2.6, color="#1e88e5", zorder=5)
        self.ln_volta_f, = ax_f.plot([], [], ls="-", lw=2.6, color="#ffd600", zorder=5)
        self.ln_raio_f, = ax_f.plot([], [], lw=3.0, color="#00e676", alpha=0.9, solid_capstyle="round", zorder=8)
        self.paradas_f = ax_f.scatter([], [], s=160, facecolor="none", edgecolor="white", lw=2.0, zorder=6)
        self.textos_paradas = []
        ax_f.scatter([self.base[1]], [self.base[0]], s=380, marker="s", color="#0d47a1", ec="white", lw=2, zorder=9)
        ax_f.text(self.base[1], self.base[0], "A", color="white", ha="center", va="center",
                  fontweight="bold", fontsize=11, zorder=10)
        self.robo_f = ax_f.scatter([self.base[1]], [self.base[0]], s=420, marker="o", color="#ffca28",
                                   ec="black", lw=2.2, zorder=11)
        self.robo_txt_f = ax_f.text(self.base[1], self.base[0], "R", ha="center", va="center",
                                    fontweight="bold", fontsize=11, zorder=12)
        self.seta_f, = ax_f.plot([], [], lw=3.2, color="black", zorder=12, solid_capstyle="round")
        ax_f.set_xlim(ext[0], ext[1])
        ax_f.set_ylim(ext[2], ext[3])
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        ax_f.set_title("MUNDO FISICO (foto aerea da lavoura)", fontsize=11, fontweight="bold", color="#2b3a2e")

        # --- Painel 2: a visao da maquina (matriz) ---
        self.img_matriz = ax_m.imshow(self._imagem_matriz(), extent=ext, interpolation="nearest")
        for k in range(n_c + 1):
            ax_m.axvline(k - 0.5, color="white", lw=0.8)
        for k in range(n_l + 1):
            ax_m.axhline(k - 0.5, color="white", lw=0.8)
        tam = 9 if max(n_l, n_c) <= 10 else 6.5
        self.textos_matriz = [[ax_m.text(c, l, "", ha="center", va="center", fontsize=tam,
                                         family="monospace", fontweight="bold") for c in range(n_c)]
                              for l in range(n_l)]
        self.ln_plan_m, = ax_m.plot([], [], ls=":", lw=1.8, color="black", alpha=0.7)
        self.ln_ida_m, = ax_m.plot([], [], ls="--", lw=2.0, color="#1565c0")
        self.ln_volta_m, = ax_m.plot([], [], ls="-", lw=2.0, color="#f9a825")
        self.cursor_m = ax_m.add_patch(mpatches.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#ffca28", lw=3, zorder=5))
        ax_m.set_xticks(range(n_c))
        ax_m.set_yticks(range(n_l))
        ax_m.tick_params(labelsize=7, length=0)
        ax_m.set_xlabel("coluna (x)", fontsize=8)
        ax_m.set_ylabel("linha (y)", fontsize=8)
        ax_m.set_title("VISAO DA MAQUINA  mapa[linha][coluna]", fontsize=11, fontweight="bold", color="#2b3a2e")
        legenda = [mpatches.Patch(color=CORES_GRID[k], label=NOMES_CELULA[k]) for k in CORES_GRID]
        legenda += [plt.Line2D([], [], ls=":", color="black", label="Rota planejada (A*)"),
                    plt.Line2D([], [], ls="--", color="#1565c0", label="Ida"),
                    plt.Line2D([], [], ls="-", color="#f9a825", label="Volta")]
        ax_m.legend(handles=legenda, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4,
                    fontsize=7.2, frameon=False)

        # --- Painel 3: telemetria ---
        ax_p.axis("off")
        ax_p.set_xlim(0, 10)
        ax_p.set_ylim(0, 10)
        ax_p.set_title("TELEMETRIA", fontsize=11, fontweight="bold", color="#2b3a2e")
        self.barras = {}
        for i, (chave, rotulo, cor) in enumerate((("bat", "BATERIA", "#2e7d32"),
                                                   ("tan", "TANQUE", "#1565c0"),
                                                   ("pul", "PULVERIZADO", "#00897b"))):
            y = 9.25 - i * 0.78
            ax_p.add_patch(mpatches.FancyBboxPatch((0.2, y), 9.6, 0.55, boxstyle="round,pad=0.02",
                                                   fc="#e3e0d8", ec="#9e9a90", lw=1))
            barra = ax_p.add_patch(mpatches.Rectangle((0.2, y), 9.6, 0.55, fc=cor, ec="none"))
            txt = ax_p.text(5.0, y + 0.275, "", ha="center", va="center", fontsize=9.2, fontweight="bold")
            self.barras[chave] = (barra, txt, rotulo)
        caixa = dict(boxstyle="round,pad=0.45", fc="white", ec="#c9c3b5")
        self.txt_telemetria = ax_p.text(0.2, 6.85, "", va="top", ha="left", fontsize=8.0,
                                        family="monospace", bbox=caixa, linespacing=1.35)
        self.txt_logs = ax_p.text(0.2, 2.55, "", va="top", ha="left", fontsize=7.8, family="monospace",
                                  bbox=dict(boxstyle="round,pad=0.45", fc="#fffbea", ec="#f2c14e"),
                                  linespacing=1.3)

    def _imagem_matriz(self):
        img = np.zeros((self.linhas, self.colunas, 3))
        for l in range(self.linhas):
            for c in range(self.colunas):
                img[l, c] = CORES_GRID.get(self.grid[l][c], (1, 1, 1))
        return img

    @staticmethod
    def _xy(pontos):
        if not pontos:
            return [], []
        return [p[1] for p in pontos], [p[0] for p in pontos]

    def renderizar_simulacao(self, pausa=0.08):
        if not (self.animar or self.salvar_gif):
            return
        # foto: so marca o que mudou (pulverizado / obstaculo descoberto)
        overlay = np.zeros((self.linhas, self.colunas, 4))
        for (l, c) in self.celulas_pulverizadas:
            overlay[l, c] = (0.05, 0.80, 0.95, 0.55)
        for (l, c) in self.obstaculos_descobertos:
            overlay[l, c] = (1.0, 0.1, 0.1, 0.25)
        self.overlay_foto.set_data(overlay)

        plano = [self.posicao_atual] + list(self.rota_planejada)
        if self.rota_planejada and self.posicao_atual in self.rota_planejada:
            plano = self.rota_planejada[self.rota_planejada.index(self.posicao_atual):]
        for ln_p, ln_i, ln_v in ((self.ln_plan_f, self.ln_ida_f, self.ln_volta_f),
                                 (self.ln_plan_m, self.ln_ida_m, self.ln_volta_m)):
            ln_p.set_data(*self._xy(plano if self.ativo else []))
            ln_i.set_data(*self._xy(self.historico_ida))
            ln_v.set_data(*self._xy(self.historico_volta))

        l, c = self.posicao_atual
        self.robo_f.set_offsets([[c, l]])
        self.robo_txt_f.set_position((c, l))
        dl, dc = self.direcao_atual
        self.seta_f.set_data([c, c + dc * 0.55], [l, l + dl * 0.55])
        if self.ultimo_raio and self.ativo:
            (rl, rc), (dl, dc), dist = self.ultimo_raio
            bateu = dist < self.alcance_sensor
            fim = dist + (0.5 if bateu else 0.0) + 0.0
            self.ln_raio_f.set_data([rc, rc + dc * max(fim, 0.5)], [rl, rl + dl * max(fim, 0.5)])
            self.ln_raio_f.set_color("#ff1744" if bateu else "#00e676")
        else:
            self.ln_raio_f.set_data([], [])

        self.paradas_f.set_offsets(np.array([[p[1], p[0]] for p in self.paradas]).reshape(-1, 2))
        for t in self.textos_paradas:
            t.remove()
        self.textos_paradas = [self.ax_foto.text(p[1] + 0.32, p[0] - 0.32, str(i + 1), color="white",
                                                 fontsize=8, fontweight="bold", zorder=7,
                                                 bbox=dict(boxstyle="circle,pad=0.15", fc="#c62828", ec="white", lw=1))
                               for i, p in enumerate(self.paradas)]

        self.img_matriz.set_data(self._imagem_matriz())
        for ll in range(self.linhas):
            for cc in range(self.colunas):
                txt = self.textos_matriz[ll][cc]
                if (ll, cc) == self.posicao_atual:
                    txt.set_text("R")
                    txt.set_color("black")
                elif (ll, cc) == self.base:
                    txt.set_text("A")
                    txt.set_color("#0d47a1")
                else:
                    v = self.grid[ll][cc]
                    txt.set_text(str(v))
                    txt.set_color("white" if v in (OBSTACULO, LAVOURA, ALVO, PULVERIZADO) else "#5d4f3a")
        self.cursor_m.set_xy((c - 0.5, l - 0.5))

        pct_bat = self.porcentagem_bateria
        cor_bat = "#2e7d32" if pct_bat > 50 else ("#f9a825" if pct_bat >= 20 else "#c62828")
        valores = {"bat": (pct_bat, f"{pct_bat:.1f}%  [{self.status_bateria}]"),
                   "tan": (self.porcentagem_tanque, f"{self.porcentagem_tanque:.0f}%  ({self.litros_tanque:.1f} L)"),
                   "pul": (self.porcentagem_pulverizacao,
                           f"{self.porcentagem_pulverizacao:.0f}%  ({len(self.celulas_pulverizadas)}/{len(self.celulas_praga)} celulas)")}
        for chave, (barra, txt, rotulo) in self.barras.items():
            pct, texto = valores[chave]
            barra.set_width(9.6 * pct / 100.0)
            if chave == "bat":
                barra.set_facecolor(cor_bat)
            txt.set_text(f"{rotulo}: {texto}")

        parada = (f"{min(self.indice_parada + 1, len(self.paradas))}/{len(self.paradas)}" if self.paradas else "-")
        self.txt_telemetria.set_text(
            f"Estado FSM   : {self.nome_estado}\n"
            f"Motor ligado?: {self.status_motor}\n"
            f"Posicao (x,y): ({c}, {l})   Parada: {parada}\n"
            f"Velocidade   : {self.velocidade_atual_bps:.1f} bl/s  Rumo: {NOMES_DIRECAO.get(self.direcao_atual, '-')}\n"
            f"Peso/consumo : {self.peso_total_kg:.0f} kg | {self.consumo_por_bloco:.2f}%/bloco\n"
            f"Ida / Volta  : {self.distancia_ida} / {self.distancia_volta} blocos\n"
            f"Energia I/P/V: {self.energia_gasta_ida:.1f} | {self.energia_gasta_pulverizacao:.1f} | {self.energia_gasta_volta:.1f} %\n"
            f"Odometria    : erro {self.erro_odometria:.2f} bl | GPS x{self.correcoes_gps}\n"
            f"Reflexos     : {self.reflexos_ativados}  Replans: {self.replanejamentos}\n"
            f"IA           : {self.diagnostico_ia}"
        )
        self.txt_logs.set_text("LOG:\n" + "\n".join(m[:52] for m in self.logs))

        self._mostrar_quadro(pausa)

    def _mostrar_quadro(self, pausa):
        self.fig.canvas.draw()
        if self.salvar_gif:
            quadro = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3])
            quadro = quadro.resize((quadro.width * 6 // 10, quadro.height * 6 // 10))
            self.frames.append((quadro, int(max(pausa, 0.08) * 1000)))
        if not self.animar:
            return
        if EM_NOTEBOOK:
            png = io.BytesIO()
            self.fig.savefig(png, format="png", dpi=72, facecolor=self.fig.get_facecolor())
            from IPython.display import Image as IPImage
            quadro = IPImage(data=png.getvalue())
            if self._handle is None:
                self._handle = display(quadro, display_id=True)
            else:
                self._handle.update(quadro)
            time.sleep(pausa)
        else:
            self.fig.canvas.flush_events()
            plt.pause(pausa)

    def exportar_gif(self, caminho="missao_robo.gif"):
        quadros = [q for q, _ in self.frames]
        duracoes = [d for _, d in self.frames]
        duracoes[-1] = 2500
        quadros[0].save(caminho, save_all=True, append_images=quadros[1:], duration=duracoes, loop=0)
        print(f"Animacao da missao salva em: {caminho} ({len(quadros)} quadros)")

    # ---------------- relatorios ----------------
    def imprimir_relatorio_final(self):
        energia_total = self.energia_gasta_ida + self.energia_gasta_pulverizacao + self.energia_gasta_volta
        ida = self.historico_ida[1:]
        volta = self.historico_volta[1:]
        comuns = len(set(ida) & set(volta))

        print("\n" + "=" * 78)
        print("RELATORIO FINAL")
        print("=" * 78)
        print(f"Status da missao       : {self.nome_estado}"
              + (" (parcial/abortada)" if self.missao_abortada else "")
              + (f" - {self.motivo_falha}" if self.motivo_falha else ""))
        print(f"Garagem / paradas      : {self.base} -> {self.paradas}")
        print(f"Ultimo diagnostico IA  : {self.diagnostico_ia}")
        print(f"Cobertura da praga     : {len(self.celulas_pulverizadas)}/{len(self.celulas_praga)} celulas "
              f"({self.porcentagem_pulverizacao:.1f}% do tanque aplicado)")
        print(f"Distancia percorrida   : {self.distancia_ida + self.distancia_volta} blocos "
              f"({self.distancia_ida} ida + {self.distancia_volta} volta)")
        print("Direcoes (N/S/L/O)     : " + " | ".join(f"{k} {v}" for k, v in self.contagem_direcoes.items()))
        if self.paradas:
            p = self.paradas[0]
            print(f"Deslocamento vetorial  : {math.hypot(p[0] - self.base[0], p[1] - self.base[1]):.2f} bl em linha "
                  f"reta ate a 1a parada | Manhattan {abs(p[0] - self.base[0]) + abs(p[1] - self.base[1])} bl")
        print(f"Tempo simulado         : ida {self.tempo_simulado_ida:.2f}s | volta {self.tempo_simulado_volta:.2f}s")
        print(f"Energia                : ida {self.energia_gasta_ida:.1f}% | pulverizacao "
              f"{self.energia_gasta_pulverizacao:.1f}% | volta {self.energia_gasta_volta:.1f}% "
              f"(previsto {self.energia_prevista:.1f}%)")
        print(f"Camada reativa         : {self.reflexos_ativados} reflexo(s), {self.replanejamentos} "
              f"replanejamento(s), obstaculos fora da foto: {self.obstaculos_descobertos}")
        print(f"Ida x Volta            : {comuns} celula(s) em comum de {len(volta)} na volta")
        print(f"Odometria              : erro max com GPS {self.erro_odometria_max:.2f} bl | "
              f"sem correcao {max(self.hist_erro_livre):.2f} bl | {self.correcoes_gps} correcao(oes)")
        print(f"BATERIA FINAL          : {self.porcentagem_bateria:.2f}% [{self.status_bateria}] "
              f"(consumido {energia_total:.1f}%)")
        print("=" * 78)

    def plotar_odometria(self, caminho_png="odometria_vs_real.png"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ext = (-0.5, self.colunas - 0.5, self.linhas - 0.5, -0.5)
        ax1.imshow(self.imagem, extent=ext, alpha=0.45)
        ax1.plot(*self._xy(self.hist_odom), "--", color="tab:blue", label="Odometria (crenca)")
        ax1.plot(*self._xy(self.hist_real_livre), ":", color="tab:orange", lw=2, label="Real sem correcao (drift)")
        ax1.plot(*self._xy(self.hist_real_gps), "-", color="tab:red", lw=2, label="Real com GPS")
        ax1.scatter([self.base[1]], [self.base[0]], marker="s", s=90, color="navy", zorder=5, label="Garagem (A)")
        ax1.set_xlim(ext[0], ext[1])
        ax1.set_ylim(ext[2], ext[3])
        ax1.set_title("Trajetoria: crenca x realidade")
        ax1.legend(fontsize=8)
        ax2.plot(self.hist_erro_livre, ":", color="tab:orange", label="Sem correcao")
        ax2.plot(self.hist_erro_gps, "-", color="tab:red", label="Com GPS")
        ax2.axhline(LIMITE_ERRO_GPS, color="gray", ls="--", lw=1, label="Limite de correcao")
        ax2.set_xlabel("passo")
        ax2.set_ylabel("erro de posicao (blocos)")
        ax2.set_title("Drift acumulado x correcao por GPS")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(caminho_png, dpi=120)
        if EM_NOTEBOOK:
            plt.show()
        else:
            plt.close(fig)
        print(f"Grafico de odometria salvo em: {caminho_png}")


# ============================================================================
# CENARIOS
# ============================================================================
MAPA_LAVOURA = [            # mapa padrao (o do codigo do professor)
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


def montar_cenario(caminho_imagem=None, resolucao=RESOLUCAO_GRID, surpresa=ATIVAR_OBSTACULO_SURPRESA):
    """Retorna (grid_conhecido, grid_real, base, fracao_praga, imagem)."""
    if caminho_imagem:
        imagem = carregar_imagem(caminho_imagem)
        grid, fracao = imagem_para_grid(imagem, resolucao)
        base = escolher_base(grid)
        print(f"Imagem '{os.path.basename(caminho_imagem)}' convertida em grid {resolucao}x{resolucao}.")
    else:
        imagem, fracao = None, None
        grid = [linha[:] for linha in MAPA_LAVOURA]
        base = (0, 0)
        print("Sem imagem: usando o mapa padrao 10x10 do professor.")
    if base is None:
        raise ValueError("Nao encontrei praga (vermelho) ou garagem acessivel nessa imagem.")
    grid_real = [linha[:] for linha in grid]
    if surpresa:
        pragas = [(l, c) for l, linha in enumerate(grid) for c, v in enumerate(linha) if v == ALVO]
        destino = min(pragas, key=lambda p: abs(p[0] - base[0]) + abs(p[1] - base[1]))
        ponto = posicionar_surpresa(grid, base, destino)
        if ponto:
            grid_real[ponto[0]][ponto[1]] = OBSTACULO
    if imagem is None:
        imagem = desenhar_fazenda_sintetica(grid_real)
    return grid, grid_real, base, fracao, imagem


def pedir_imagem():
    """No Colab abre o seletor de arquivos; fora dele usa o argumento da linha de comando."""
    for arg in sys.argv[1:]:
        if arg.lower().endswith((".png", ".jpg", ".jpeg")) and os.path.exists(arg):
            return arg
    try:
        from google.colab import files
        print("Envie a imagem aerea da lavoura (ou cancele para usar o mapa padrao):")
        enviados = files.upload()
        if enviados:
            return next(iter(enviados))
    except Exception:
        pass
    return None


# ============================================================================
# TESTES
# ============================================================================
def executar_testes():
    assert ler_sensor_1d([0, 0, 0, 1, 0, 0], 5) == 3
    assert ler_sensor_1d([0, 0, 0, 0, 0, 0], 4) == 4
    assert ler_sensor_1d([1, 0, 0, 0, 0, 0], 5) == 0
    assert ler_sensor_raycast([[0, 0], [0, 0]], (0, 0), (-1, 0), 3) == 0

    # a "foto" desenhada a partir da matriz deve voltar a ser a mesma matriz
    foto = desenhar_fazenda_sintetica(MAPA_LAVOURA)
    grid_lido, _ = imagem_para_grid(foto, 10)
    assert grid_lido == MAPA_LAVOURA, "conversao imagem -> grid falhou"

    X, y = carregar_dados_treinamento()

    def missao(grid=MAPA_LAVOURA, real=None, **kw):
        robo = RoboAgricolaAutonomo(grid=grid, base=(0, 0), X_treino=X, y_treino=y, grid_real=real,
                                    animar=False, gerar_grafico=False, **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            robo.operar()
        return robo

    r = missao()
    assert r.nome_estado == "Concluido" and r.pulverizou_alvo and r.posicao_atual == (0, 0)
    assert r.porcentagem_pulverizacao == 100.0 and r.porcentagem_tanque == 0.0
    r = missao(forcar_cenario="SAUDAVEL")
    assert r.nome_estado == "Concluido" and not r.pulverizou_alvo
    g, real, base, _, _ = montar_cenario(None, surpresa=True)
    r = missao(grid=g, real=real)
    assert r.nome_estado == "Concluido" and r.reflexos_ativados >= 1 and r.obstaculos_descobertos
    cercado = [linha[:] for linha in MAPA_LAVOURA]
    for a in (6, 7, 8):          # a barra alcanca diagonais: cerca as 8 vizinhas
        for b in (7, 8, 9):
            if (a, b) != (7, 8):
                cercado[a][b] = OBSTACULO
    r = missao(grid=cercado)
    assert r.nome_estado == "FalhaCritica" and r.distancia_ida == 0
    r = missao(bateria_inicial=40.0)
    assert r.nome_estado == "FalhaCritica" and r.distancia_ida == 0
    r = missao(usar_ruido=False, forcar_cenario="SAUDAVEL")
    assert r.erro_odometria_max < 1e-9
    print("Todos os testes passaram.")


# ============================================================================
# PROGRAMA PRINCIPAL
# ============================================================================
if __name__ == "__main__":
    if "--testes" in sys.argv:
        executar_testes()
        sys.exit(0)

    X_treino, y_treino = carregar_dados_treinamento()
    CAMINHO_IMAGEM = pedir_imagem()       # ou escreva aqui: "lavoura_1.png"

    grid, grid_real, base, fracao, imagem = montar_cenario(CAMINHO_IMAGEM)

    robo = RoboAgricolaAutonomo(
        grid=grid,                 # o que o robo sabe (a foto)
        grid_real=grid_real,       # o que existe de verdade (foto + caminhonete)
        base=base,
        X_treino=X_treino,
        y_treino=y_treino,
        fracao_praga=fracao,
        imagem=imagem,
        salvar_gif=SALVAR_GIF,
        seed=42,
    )
    robo.operar()
