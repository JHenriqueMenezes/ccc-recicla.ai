"""Recicla.ai: diz se o resíduo é orgânico ou reciclável a partir de uma foto ou da câmera.

Uso:
    python scripts/app.py
    python scripts/app.py --camera 0                                  # já abre com a webcam
    python scripts/app.py --camera http://IP_DO_CELULAR:4747/video    # DroidCam
    python scripts/app.py --modelo caminho/outro_modelo.onnx

Foto: "Abrir arquivo..."; "<" e ">" (ou as setas) percorrem as outras fotos da mesma pasta.
"Colar" (ou Ctrl+V) analisa uma imagem copiada, por exemplo no navegador.
Vídeo: "Abrir arquivo..." também aceita MP4, AVI, MOV, MKV e WEBM, tocados no ritmo original.
Câmera: "Ligar câmera" classifica o vídeo ao vivo; "Capturar" (ou espaço) congela o quadro atual.
"Usar só o centro" classifica apenas a região dentro do retângulo.
"Destacar objeto" localiza o objeto com src/segmentacao.py (GrabCut ou Otsu) e desenha o
contorno com o rótulo previsto. É só visual: a classificação não muda.
"Mostrar etapas" exibe abaixo da imagem as etapas da segmentação.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageTk

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.classificador import Classificador  # noqa: E402
from src.segmentacao import Segmentacao, segmentar  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXT_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LIMIAR_CONFIANCA = 0.85
VISOR = (640, 480)
MINIATURA = 200
SUAVIZACAO = 0.35
"""Peso do quadro novo na média das probabilidades da câmera (evita que o resultado pisque)."""
NEUTRO = "#5f6368"
CORES = {"organico": "#7a4a1e", "reciclavel": "#0a7f5a"}  # marrom: orgânico (CONAMA 275/2001)
ROTULOS = {"organico": "Orgânico", "reciclavel": "Reciclável"}
DESCARTE = {
    "organico": "Lixeira marrom (orgânico). Restos de comida, cascas e folhas podem ir para "
                "a compostagem.",
    "reciclavel": "Coleta seletiva: papel (azul), plástico (vermelho), vidro (verde) ou metal "
                  "(amarelo). Separe limpo e seco.",
}
METODOS = {"GrabCut": "grabcut", "Otsu": "otsu"}


def hex_para_rgb(cor: str) -> tuple[int, int, int]:
    return tuple(int(cor[i:i + 2], 16) for i in (1, 3, 5))


def fonte(tamanho: int) -> ImageFont.ImageFont:
    """Fonte com acentos para o rótulo (o cv2.putText não desenha "â" nem "á")."""
    for nome in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            pass
    return ImageFont.load_default()


def icone() -> Image.Image:
    """Ícone da janela: símbolo de reciclagem branco num círculo verde."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((1, 1, 63, 63), fill=CORES["reciclavel"])
    for nome in ("seguisym.ttf", "DejaVuSans.ttf"):
        try:
            d.text((32, 33), "♻", font=ImageFont.truetype(nome, 46), fill="white", anchor="mm")
            break
        except OSError:
            pass
    return img


def retangulo_central(img: np.ndarray, frac: float) -> tuple[int, int, int, int]:
    """Retângulo (x, y, w, h) da fração central da imagem (no mínimo 1 x 1 pixel)."""
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * frac)), max(1, int(w * frac))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def recorte_central(img: np.ndarray, frac: float) -> np.ndarray:
    x, y, w, h = retangulo_central(img, frac)
    return img[y:y + h, x:x + w]


class Camera:
    """Lê os quadros numa thread e guarda só o mais recente, para o vídeo não acumular atraso.

    Aceita webcam (índice), URL (DroidCam) ou arquivo de vídeo; o arquivo é lido no ritmo do
    próprio FPS, senão ele acabaria em menos de um segundo.
    """

    def __init__(self, fonte_video: str):
        self.arquivo = not fonte_video.isdigit() and Path(fonte_video).is_file()
        self.cap = cv2.VideoCapture(int(fonte_video) if fonte_video.isdigit() else fonte_video)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError(f"Não consegui abrir {'o vídeo' if self.arquivo else 'a câmera'} {fonte_video!r}.")
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.arquivo else 0
        self.intervalo = (1 / fps if 0 < fps < 240 else 1 / 30) if self.arquivo else 0
        self.quadro: np.ndarray | None = None
        self.contador = 0
        self.ativa = True
        self.trava = threading.Lock()
        threading.Thread(target=self._ler, daemon=True).start()

    def _ler(self) -> None:
        proximo = time.perf_counter()
        while self.ativa:
            ok, quadro = self.cap.read()
            if not ok:
                break
            with self.trava:
                self.quadro, self.contador = quadro, self.contador + 1
            if self.intervalo:
                proximo += self.intervalo
                time.sleep(max(0.0, proximo - time.perf_counter()))
        self.ativa = False
        self.cap.release()

    def ler(self) -> tuple[np.ndarray | None, int]:
        """Quadro mais recente e quantos quadros já foram lidos (para saber se ele é novo)."""
        with self.trava:
            return self.quadro, self.contador

    def fechar(self) -> None:
        self.ativa = False


class App:
    def __init__(self, raiz: tk.Tk, modelo: str, camera: str = "0"):
        self.raiz = raiz
        self.clf = Classificador(modelo)
        self.img: np.ndarray | None = None
        self.seg: Segmentacao | None = None
        self.previsao: tuple[str, float] | None = None
        self.arquivos: list[Path] = []
        self.indice = -1
        self.agendado: str | None = None
        self.fonte = fonte(16)

        self.camera: Camera | None = None
        self.agendado_camera: str | None = None
        self.ultimo_quadro = 0
        self.media: np.ndarray | None = None
        self.seg_ocupada = False
        self.seg_nova: tuple[int, Segmentacao] | None = None
        self.seg_geracao = 0
        self.seg_miniaturas: Segmentacao | None = None
        self.t_quadro: float | None = None
        self.fps = 0.0

        raiz.title("Recicla.ai")
        raiz.configure(padx=12, pady=12)
        raiz.resizable(False, False)
        raiz.protocol("WM_DELETE_WINDOW", self.fechar)
        self.icone = ImageTk.PhotoImage(icone())
        raiz.iconphoto(True, self.icone)

        topo = ttk.Frame(raiz)
        topo.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(topo, text="Recicla.ai", font=("Segoe UI", 20, "bold")).pack(side="left")
        ttk.Label(topo, text="orgânico ou reciclável?", font=("Segoe UI", 12),
                  foreground="#666").pack(side="left", padx=(10, 0), pady=(8, 0))

        entrada = ttk.Frame(raiz)
        entrada.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.botao(entrada, "Abrir arquivo...", self.escolher).pack(side="left")
        self.botao(entrada, "Colar (Ctrl+V)", self.colar).pack(side="left", padx=(4, 0))
        self.botao(entrada, "<", lambda: self.navegar(-1), width=3).pack(side="left", padx=(8, 0))
        self.botao(entrada, ">", lambda: self.navegar(1), width=3).pack(side="left")
        ttk.Separator(entrada, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(entrada, text="Câmera:").pack(side="left")
        self.fonte_camera = tk.StringVar(value=camera)
        campo = ttk.Entry(entrada, textvariable=self.fonte_camera, width=24)
        campo.pack(side="left", padx=4)
        campo.bind("<Return>", lambda _: self.alternar_camera())
        self.botao_camera = self.botao(entrada, "Ligar câmera", self.alternar_camera, width=15)
        self.botao_camera.pack(side="left")
        self.botao_capturar = self.botao(entrada, "Capturar (espaço)", self.capturar)
        self.botao_capturar.pack(side="left", padx=(4, 0))
        self.botao_capturar.state(["disabled"])

        opcoes = ttk.Frame(raiz)
        opcoes.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.usar_centro = tk.BooleanVar(value=True)
        ttk.Checkbutton(opcoes, text="Usar só o centro", variable=self.usar_centro,
                        command=self.atualizar, takefocus=False).pack(side="left", padx=(0, 4))
        self.frac = tk.DoubleVar(value=0.6)
        ttk.Scale(opcoes, from_=0.3, to=1.0, variable=self.frac, length=120, takefocus=False,
                  command=lambda _=None: self.atualizar_depois()).pack(side="left")
        self.frac_txt = ttk.Label(opcoes, width=5)
        self.frac_txt.pack(side="left")
        self.destacar = tk.BooleanVar(value=True)
        ttk.Checkbutton(opcoes, text="Destacar objeto", variable=self.destacar,
                        command=self.atualizar, takefocus=False).pack(side="left", padx=(16, 4))
        self.metodo = tk.StringVar(value="GrabCut")
        combo = ttk.Combobox(opcoes, textvariable=self.metodo, values=list(METODOS),
                             state="readonly", width=8, takefocus=False)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda _: self.atualizar())
        self.mostrar_etapas = tk.BooleanVar(value=False)
        ttk.Checkbutton(opcoes, text="Mostrar etapas", variable=self.mostrar_etapas,
                        command=self.atualizar, takefocus=False).pack(side="left", padx=(16, 0))

        self.foto = ImageTk.PhotoImage(Image.new("RGB", VISOR, "#222222"))
        self.visor = tk.Label(raiz, bg="#222", image=self.foto, width=VISOR[0], height=VISOR[1])
        self.visor.grid(row=3, column=0, sticky="n")
        # Largura fixa: um nome de arquivo ou URL comprida não alarga a janela.
        self.nome_arquivo = ttk.Label(raiz, text="Nenhuma imagem", foreground="#666", width=88)
        self.nome_arquivo.grid(row=4, column=0, sticky="w", pady=(4, 0))

        lado = ttk.Frame(raiz)
        lado.grid(row=3, column=1, rowspan=2, sticky="n", padx=(16, 0))
        self.cartao = tk.Frame(lado, bg=NEUTRO, padx=14, pady=10)
        self.cartao.pack(fill="x")
        self.resultado = tk.Label(self.cartao, text="—", font=("Segoe UI", 26, "bold"),
                                  fg="white", bg=NEUTRO, width=11, anchor="w")
        self.resultado.pack(anchor="w")
        self.confianca = tk.Label(self.cartao, text="Aguardando imagem",
                                  font=("Segoe UI", 12), fg="white", bg=NEUTRO, anchor="w")
        self.confianca.pack(anchor="w")

        ttk.Label(lado, text="Onde descartar", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(12, 0))
        # Altura fixa: com a câmera o texto troca a cada quadro, e o painel não deve pular.
        self.descarte = tk.Label(lado, text="—", wraplength=270, justify="left", anchor="nw",
                                 height=3)
        self.descarte.pack(anchor="w", fill="x", pady=(2, 10))

        ttk.Label(lado, text="Probabilidades", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.barras: dict[str, tuple[tk.Canvas, ttk.Label]] = {}
        for nome in self.clf.nomes:
            linha = ttk.Frame(lado)
            linha.pack(anchor="w", pady=2)
            ttk.Label(linha, text=ROTULOS.get(nome, nome), width=13).pack(side="left")
            c = tk.Canvas(linha, width=150, height=14, bg="#eee", highlightthickness=0)
            c.pack(side="left")
            v = ttk.Label(linha, width=6)
            v.pack(side="left", padx=(4, 0))
            self.barras[nome] = (c, v)

        self.aviso = ttk.Label(lado, text="", foreground="#b35c00", wraplength=270)
        self.aviso.pack(anchor="w", pady=(12, 0))
        self.aviso_seg = ttk.Label(lado, text="", foreground="#b35c00", wraplength=270)
        self.aviso_seg.pack(anchor="w", pady=(4, 0))
        self.tempos = ttk.Label(lado, text="", foreground="#666")
        self.tempos.pack(anchor="w", pady=(4, 0))

        self.etapas = ttk.Frame(raiz)
        self.etapas.grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.etapas.grid_remove()
        self.miniaturas: list[tuple[tk.Label, ttk.Label]] = []
        self.fotos_etapas: list[ImageTk.PhotoImage] = []
        for i in range(4):
            quadro = ttk.Frame(self.etapas)
            quadro.grid(row=0, column=i, padx=(0, 8), sticky="n")
            img = tk.Label(quadro, bg="#222")
            img.pack()
            txt = ttk.Label(quadro, text="")
            txt.pack(anchor="w")
            self.miniaturas.append((img, txt))

        raiz.bind("<Left>", self.tecla(lambda: self.navegar(-1)))
        raiz.bind("<Right>", self.tecla(lambda: self.navegar(1)))
        raiz.bind("<space>", self.tecla(self.capturar))
        raiz.bind("<Control-v>", self.tecla(self.colar))
        raiz.bind("<Control-V>", self.tecla(self.colar))
        self.mostrar_vazio()
        self.atualizar()

    @staticmethod
    def botao(pai: tk.Misc, texto: str, comando, **kw) -> ttk.Button:
        """Botão que não pega o foco, para o espaço e as setas continuarem sendo atalhos."""
        return ttk.Button(pai, text=texto, command=comando, takefocus=False, **kw)

    @staticmethod
    def tecla(acao):
        """Atalho de teclado que não age enquanto se digita no campo da câmera."""
        def ao_teclar(evento: tk.Event) -> None:
            if not isinstance(evento.widget, ttk.Entry):
                acao()
        return ao_teclar

    # Fontes de imagem: arquivo ou câmera

    def escolher(self) -> None:
        caminho = filedialog.askopenfilename(
            title="Escolha uma imagem ou um vídeo",
            filetypes=[("Imagens e vídeos", " ".join(f"*{e}" for e in sorted(EXT | EXT_VIDEO))),
                       ("Imagens", " ".join(f"*{e}" for e in sorted(EXT))),
                       ("Vídeos", " ".join(f"*{e}" for e in sorted(EXT_VIDEO))),
                       ("Todos os arquivos", "*.*")])
        if caminho:
            self.abrir(Path(caminho))

    def abrir(self, p: Path) -> None:
        """Abre um vídeo (como a câmera) ou uma foto (e lista as outras fotos da pasta)."""
        self.desligar_camera()
        if p.suffix.lower() in EXT_VIDEO:
            self.fonte_camera.set(str(p))
            self.alternar_camera()
            return
        self.arquivos = sorted(f for f in p.parent.iterdir() if f.suffix.lower() in EXT)
        self.indice = self.arquivos.index(p) if p in self.arquivos else 0
        self.carregar(p)

    def colar(self) -> None:
        """Cola uma imagem copiada (no navegador, num print de tela) ou um arquivo copiado na pasta."""
        try:
            conteudo = ImageGrab.grabclipboard()
        except (OSError, NotImplementedError):
            conteudo = None
        if isinstance(conteudo, list):
            arquivos = [Path(c) for c in conteudo if Path(c).suffix.lower() in EXT | EXT_VIDEO]
            if arquivos:
                self.abrir(arquivos[0])
                return
        elif isinstance(conteudo, Image.Image):
            self.desligar_camera()
            self.img = cv2.cvtColor(np.asarray(conteudo.convert("RGB")), cv2.COLOR_RGB2BGR)
            self.arquivos, self.indice = [], -1
            self.nome_arquivo.config(text=f"Imagem colada  ·  {conteudo.width} x {conteudo.height}")
            self.atualizar()
            return
        messagebox.showinfo("Recicla.ai", "Não há imagem na área de transferência.\n\nNo navegador, "
                            "clique com o botão direito numa imagem e escolha \"Copiar imagem\".")

    def navegar(self, passo: int) -> None:
        if self.arquivos:
            self.indice = (self.indice + passo) % len(self.arquivos)
            self.carregar(self.arquivos[self.indice])

    def carregar(self, caminho: Path) -> None:
        img = cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Recicla.ai", f"Não consegui abrir:\n{caminho}")
            return
        self.img = img
        pos = f"  ({self.indice + 1}/{len(self.arquivos)})" if self.arquivos else ""
        self.nome_arquivo.config(text=f"{caminho.name}{pos}  ·  {img.shape[1]} x {img.shape[0]}")
        self.atualizar()

    def alternar_camera(self) -> None:
        if self.camera is not None:
            self.desligar_camera()
            self.nome_arquivo.config(text="Câmera desligada")
            return
        fonte_video = self.fonte_camera.get().strip() or "0"
        anterior = self.nome_arquivo.cget("text")
        self.nome_arquivo.config(text=f"Abrindo a câmera {fonte_video}...")
        self.raiz.config(cursor="watch")
        self.raiz.update_idletasks()
        try:
            self.camera = Camera(fonte_video)
        except OSError as e:
            self.nome_arquivo.config(text=anterior)
            messagebox.showerror("Recicla.ai", f"{e}\n\nUse 0, 1... para webcams ou a URL do "
                                 "vídeo (DroidCam: http://IP_DO_CELULAR:4747/video).")
            return
        finally:
            self.raiz.config(cursor="")
        self.raiz.focus_set()
        self.arquivos, self.indice = [], -1
        self.seg, self.media, self.ultimo_quadro = None, None, 0
        self.t_quadro, self.fps = None, 0.0
        self.seg_geracao += 1
        self.botao_camera.config(text="Parar vídeo" if self.camera.arquivo else "Desligar câmera")
        self.botao_capturar.state(["!disabled"])
        self.nome_arquivo.config(text=f"{Path(fonte_video).name} (vídeo)" if self.camera.arquivo
                                 else f"Câmera {fonte_video} (ao vivo)")
        self.quadro_camera()

    def desligar_camera(self) -> None:
        if self.camera is None:
            return
        self.camera.fechar()
        self.camera = None
        if self.agendado_camera:
            self.raiz.after_cancel(self.agendado_camera)
            self.agendado_camera = None
        self.seg_geracao += 1  # descarta a segmentação que ainda estiver rodando
        self.media = None
        self.botao_camera.config(text="Ligar câmera")
        self.botao_capturar.state(["disabled"])

    def capturar(self) -> None:
        """Congela o quadro atual e o analisa como foto: segmentação completa e sem média."""
        if self.camera is None or self.img is None:
            return
        self.desligar_camera()
        self.nome_arquivo.config(text=f"Quadro capturado ({time.strftime('%H:%M:%S')})")
        self.atualizar()

    def quadro_camera(self) -> None:
        """Laço da câmera: analisa o quadro mais recente sempre que chega um novo."""
        self.agendado_camera = None
        cam = self.camera
        if cam is None:
            return
        if not cam.ativa:
            self.desligar_camera()
            self.nome_arquivo.config(text="Fim do vídeo" if cam.arquivo else "A câmera parou de enviar imagens")
            return
        quadro, contador = cam.ler()
        if quadro is not None and contador != self.ultimo_quadro:
            self.ultimo_quadro = contador
            self.img = quadro
            self.atualizar(ao_vivo=True)
        self.agendado_camera = self.raiz.after(10, self.quadro_camera)

    def fechar(self) -> None:
        self.desligar_camera()
        self.raiz.destroy()

    # Análise

    def atualizar_depois(self) -> None:
        """Ao arrastar o controle deslizante, espera ele parar: o GrabCut leva centenas de ms."""
        self.frac_txt.config(text=f"{round(self.frac.get(), 2):.0%}" if self.usar_centro.get() else "")
        if self.agendado:
            self.raiz.after_cancel(self.agendado)
        self.agendado = self.raiz.after(150, self.atualizar)

    def atualizar(self, ao_vivo: bool = False) -> None:
        self.agendado = None
        frac = round(self.frac.get(), 2)
        self.frac_txt.config(text=f"{frac:.0%}" if self.usar_centro.get() else "")
        if self.img is None or (self.camera is not None and not ao_vivo):
            return  # com a câmera ligada, o próximo quadro já usa as opções novas
        try:
            self.analisar(frac, ao_vivo)
        except Exception as e:  # entrada inesperada: avisa em vez de deixar a tela pela metade
            if ao_vivo:
                self.nome_arquivo.config(text=f"Erro ao analisar o quadro: {e}")
            else:
                messagebox.showerror("Recicla.ai", f"Não consegui analisar esta imagem:\n{e}")

    def analisar(self, frac: float, ao_vivo: bool) -> None:
        """Classifica, segmenta e atualiza a tela com a imagem atual."""
        if ao_vivo:
            agora = time.perf_counter()
            if self.t_quadro is not None:
                inst = 1 / max(agora - self.t_quadro, 1e-3)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            self.t_quadro = agora

        t0 = time.perf_counter()
        entrada = recorte_central(self.img, frac) if self.usar_centro.get() else self.img
        probs = self.clf.probabilidades(entrada)
        t_clf = (time.perf_counter() - t0) * 1000
        if ao_vivo:
            self.media = probs if self.media is None else SUAVIZACAO * probs + (1 - SUAVIZACAO) * self.media
            probs = self.media
        i = int(np.argmax(probs))
        nome, conf = self.clf.nomes[i], float(probs[i])
        self.previsao = (nome, conf)

        retangulo = retangulo_central(self.img, frac) if self.usar_centro.get() else None
        metodo = METODOS[self.metodo.get()]
        if not self.destacar.get():
            self.seg = None
        elif ao_vivo:
            self.segmentar_em_segundo_plano(self.img, retangulo, metodo)
        else:
            self.seg = segmentar(self.img, retangulo, metodo)

        cor = CORES.get(nome, NEUTRO)
        for w in (self.cartao, self.resultado, self.confianca):
            w.config(bg=cor)
        self.resultado.config(text=ROTULOS.get(nome, nome))
        baixa = round(conf, 2) < LIMIAR_CONFIANCA  # pelo valor exibido: "85% (baixa)" confundiria
        self.confianca.config(text=f"Confiança: {conf:.0%}" + (" (baixa)" if baixa else ""))
        self.aviso.config(text="" if not baixa else
                          "Confiança baixa: o modelo não tem certeza. Tente aproximar o objeto "
                          "ou deixá-lo dentro do retângulo. Rejeitos (papel higiênico, fralda, "
                          "guardanapo sujo) não são recicláveis: vão no lixo comum.")
        self.descarte.config(text=DESCARTE.get(nome, "—"))
        for n, p in zip(self.clf.nomes, probs):
            c, v = self.barras[n]
            c.delete("all")
            c.create_rectangle(0, 0, int(150 * float(p)), 14, fill=CORES.get(n, "#555"), width=0)
            v.config(text=f"{float(p):.0%}")
        self.aviso_seg.config(text="Objeto não localizado; classificação feita na região selecionada."
                              if self.seg is not None and self.seg.contorno is None else "")
        tempos = f"Classificação: {t_clf:.1f} ms"
        if self.seg is not None:
            tempos = f"Segmentação: {self.seg.tempo_ms:.1f} ms\n{tempos}"
        if ao_vivo and self.fps:
            tempos += f"\nVídeo: {self.fps:.0f} quadros/s"
        self.tempos.config(text=tempos)
        self.mostrar(frac)
        self.mostrar_miniaturas()

    def segmentar_em_segundo_plano(self, img: np.ndarray, retangulo: tuple[int, int, int, int] | None,
                                   metodo: str) -> None:
        """Na câmera, a segmentação roda numa thread (o GrabCut leva centenas de ms) e o contorno
        desenhado é o do último quadro já segmentado."""
        nova, self.seg_nova = self.seg_nova, None
        if nova is not None and nova[0] == self.seg_geracao:
            self.seg = nova[1]
        if self.seg_ocupada:
            return
        self.seg_ocupada = True
        geracao = self.seg_geracao

        def tarefa() -> None:
            try:
                self.seg_nova = (geracao, segmentar(img, retangulo, metodo))
            finally:
                self.seg_ocupada = False

        threading.Thread(target=tarefa, daemon=True).start()

    # Desenho

    def mostrar_vazio(self) -> None:
        imagem = Image.new("RGB", VISOR, "#222222")
        d = ImageDraw.Draw(imagem)
        texto = "Abra um arquivo, cole uma imagem (Ctrl+V) ou ligue a câmera"
        esq, topo, dir_, base = d.textbbox((0, 0), texto, font=self.fonte)
        d.text(((VISOR[0] - dir_ - esq) / 2, (VISOR[1] - base - topo) / 2), texto,
               font=self.fonte, fill=(150, 150, 150))
        self.foto = ImageTk.PhotoImage(imagem)
        self.visor.config(image=self.foto)

    def mostrar(self, frac: float) -> None:
        rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        escala = min(VISOR[0] / w, VISOR[1] / h)
        rgb = cv2.resize(rgb, (max(1, int(w * escala)), max(1, int(h * escala))), interpolation=cv2.INTER_AREA)
        if self.usar_centro.get() and frac < 1:
            h2, w2 = rgb.shape[:2]
            ch, cw = int(h2 * frac), int(w2 * frac)
            y, x = (h2 - ch) // 2, (w2 - cw) // 2
            escuro = (rgb * 0.45).astype(np.uint8)
            escuro[y:y + ch, x:x + cw] = rgb[y:y + ch, x:x + cw]
            rgb = escuro
            cv2.rectangle(rgb, (x, y), (x + cw, y + ch), (255, 255, 255), 2)

        rotulo = None
        if self.seg is not None and self.seg.contorno is not None and self.previsao is not None:
            nome, conf = self.previsao
            cor = hex_para_rgb(CORES.get(nome, NEUTRO))
            pontos = np.round(self.seg.contorno * escala).astype(np.int32)
            cv2.drawContours(rgb, [pontos], -1, cor, 3)
            bx, by, _, _ = self.seg.bbox
            rotulo = (f"{ROTULOS.get(nome, nome)} {conf:.0%}", cor, int(bx * escala), int(by * escala))

        imagem = Image.fromarray(rgb)
        if rotulo:
            self.escrever_rotulo(imagem, *rotulo)
        self.foto = ImageTk.PhotoImage(imagem)
        self.visor.config(image=self.foto, width=VISOR[0], height=VISOR[1])

    def escrever_rotulo(self, imagem: Image.Image, texto: str, cor: tuple[int, int, int], x: int, y: int) -> None:
        """Rótulo com fundo na cor da classe, logo acima do bbox (ou dentro dele, se não couber)."""
        d = ImageDraw.Draw(imagem)
        esq, topo, dir_, base = d.textbbox((0, 0), texto, font=self.fonte)
        lw, lh = dir_ - esq + 12, base - topo + 8
        x = min(max(x, 0), max(0, imagem.width - lw))
        y = y - lh if y - lh >= 0 else y
        d.rectangle((x, y, x + lw, y + lh), fill=cor)
        d.text((x + 6 - esq, y + 4 - topo), texto, font=self.fonte, fill=(255, 255, 255))

    def mostrar_miniaturas(self) -> None:
        if not (self.mostrar_etapas.get() and self.seg is not None):
            self.etapas.grid_remove()
            self.seg_miniaturas = None
            return
        if self.seg is self.seg_miniaturas:
            return  # na câmera, as etapas só mudam quando chega uma segmentação nova
        self.seg_miniaturas = self.seg
        nomes = ["Original", "Filtro bilateral", f"Máscara ({self.metodo.get()} + morfologia)", "Contorno"]
        self.fotos_etapas = []
        for (rotulo_img, rotulo_txt), etapa, nome in zip(self.miniaturas, self.seg.etapas.values(), nomes):
            h, w = etapa.shape[:2]
            escala = min(MINIATURA / w, MINIATURA * 3 / 4 / h)  # cabe em 200 x 150 (fotos em pé também)
            mini = cv2.resize(cv2.cvtColor(etapa, cv2.COLOR_BGR2RGB),
                              (max(1, round(w * escala)), max(1, round(h * escala))), interpolation=cv2.INTER_AREA)
            foto = ImageTk.PhotoImage(Image.fromarray(mini))
            self.fotos_etapas.append(foto)
            rotulo_img.config(image=foto)
            rotulo_txt.config(text=nome)
        self.etapas.grid()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=str(RAIZ / "models" / "binario.onnx"))
    p.add_argument("--camera", help="Liga a câmera ao abrir: índice (0, 1...) ou URL do vídeo (ex.: DroidCam)")
    a = p.parse_args()
    raiz = tk.Tk()
    if not Path(a.modelo).exists():
        raiz.withdraw()
        msg = f"Modelo não encontrado:\n{a.modelo}\n\nBaixe o binario.onnx e coloque na pasta models/ (veja o README)."
        messagebox.showerror("Recicla.ai", msg)
        sys.exit(msg)
    app = App(raiz, a.modelo, a.camera or "0")
    if a.camera is not None:
        raiz.after(100, app.alternar_camera)
    raiz.mainloop()


if __name__ == "__main__":
    main()
