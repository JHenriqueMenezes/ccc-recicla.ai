"""Recicla.ai: diz se cada resíduo da imagem é orgânico, reciclável ou rejeito (foto, vídeo ou câmera).

Uso:
    python scripts/app.py
    python scripts/app.py --camera 0                                  # já abre com a webcam
    python scripts/app.py --camera http://IP_DO_CELULAR:4747/video    # DroidCam
    python scripts/app.py --tema claro                                # tema claro (bom em projetor)
    python scripts/app.py --modelo outro.onnx --detector outro_detector.onnx --geral outro_geral.onnx

"Abrir arquivo" abre fotos (e "‹" "›" percorrem a pasta) ou vídeos; "Colar" (Ctrl+V) usa uma
imagem copiada; "Ligar câmera" classifica ao vivo e "Capturar" (espaço) congela o quadro.
"Área analisada": fração central da imagem usada (100% = imagem inteira).
"Vários itens": o detector (src/detector.py) localiza cada objeto conhecido e os classificadores
decidem orgânico ou reciclável em cada um; sem objeto conhecido, vale a área analisada inteira.
Em toda decisão de classificador, o classificador geral (src/geral.py, ImageNet) vem primeiro: se
ele reconhece um alimento ou uma embalagem, a categoria vem do objeto; senão, decide o da equipe.
"Destacar objeto": contorno com GrabCut ou Otsu (src/segmentacao.py). É só visual.
"Mostrar etapas": exibe as etapas da segmentação.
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

try:  # tema Sun Valley (visual do Windows 11); sem ele o app usa o tema padrão do Tk
    import sv_ttk
except ImportError:
    sv_ttk = None

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.classificador import Classificador  # noqa: E402
from src.detector import Detector, Item, identificar  # noqa: E402
from src.geral import ClassificadorGeral, Decisao, decidir  # noqa: E402
from src.segmentacao import Segmentacao, segmentar, segmentar_caixa  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXT_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LIMIAR_CONFIANCA = 0.85
LIMIAR_DETECTOR = 0.50
"""Para alimentos a confiança é a do detector, que costuma ficar entre 0,5 e 0,9 quando acerta."""
MINIATURA = (200, 150)
LARGURA_PAINEL = 360
SUAVIZACAO = 0.35
"""Peso do quadro novo na média das probabilidades da câmera (evita que o resultado pisque)."""
FONTE = "Segoe UI"
# Cores da Resolução CONAMA 275/2001: marrom para orgânico, cinza para rejeito (não reciclável).
CORES = {"organico": "#7a4a1e", "reciclavel": "#0a7f5a", "rejeito": "#6b6b6b"}
NEUTRO = "#5f6368"
MISTO = "#3d4b55"
ROTULOS = {"organico": "Orgânico", "reciclavel": "Reciclável", "rejeito": "Rejeito"}
PLURAIS = {"organico": ("orgânico", "orgânicos"), "reciclavel": ("reciclável", "recicláveis"),
           "rejeito": ("rejeito", "rejeitos")}
ICONES = {"organico": "☘", "reciclavel": "♻", "rejeito": "✖", "misto": "⚠",
          None: "…"}  # ☘ ♻ ✖ ⚠ …
LIXEIRAS = [
    ("organico", "Orgânico", "#7a4a1e"),
    ("reciclavel", "Papel", "#1e63c4"),
    ("reciclavel", "Plástico", "#d63a32"),
    ("reciclavel", "Vidro", "#2e8b3a"),
    ("reciclavel", "Metal", "#f2b705"),
    ("rejeito", "Rejeito", "#7d7d7d"),
]
DESCARTE = {
    "organico": "Restos de comida, cascas e folhas vão na lixeira marrom ou na compostagem.",
    "reciclavel": "Vai para a coleta seletiva, na lixeira do material. Separe limpo e seco.",
    "rejeito": "Não é reciclável nem compostável: vai no lixo comum (lixeira cinza).",
}
DESCARTE_MISTO = {
    "organico": "orgânicos na marrom ou na compostagem",
    "reciclavel": "recicláveis na coleta seletiva, limpos e secos",
    "rejeito": "rejeitos no lixo comum",
}
METODOS = {"GrabCut": "grabcut", "Otsu": "otsu"}
TEMAS = {
    "escuro": dict(sv="dark", fundo="#1c1c1c", topo="#232323", cartao="#272727", borda="#383838",
                   texto="#fafafa", texto2="#a8a8a8", visor="#111111", apagado="#3b3b3b",
                   trilho="#3a3a3a", aviso="#ffb454"),
    "claro": dict(sv="light", fundo="#fafafa", topo="#f0f0f0", cartao="#ffffff", borda="#dcdcdc",
                  texto="#1c1c1c", texto2="#5f5f5f", visor="#262626", apagado="#d9d9d9",
                  trilho="#e8e8e8", aviso="#b35c00"),
}


def hex_para_rgb(cor: str) -> tuple[int, int, int]:
    return tuple(int(cor[i:i + 2], 16) for i in (1, 3, 5))


def fonte(tamanho: int, simbolos: bool = False) -> ImageFont.ImageFont:
    """Fonte com acentos para os rótulos (o cv2.putText não desenha "â" nem "á")."""
    nomes = ("seguisym.ttf", "DejaVuSans.ttf") if simbolos else ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
    for nome in nomes:
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            pass
    return ImageFont.load_default()


def icone(tamanho: int = 64) -> Image.Image:
    """Ícone do app: símbolo de reciclagem branco num círculo verde."""
    img = Image.new("RGBA", (tamanho, tamanho), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((1, 1, tamanho - 1, tamanho - 1), fill=CORES["reciclavel"])
    d.text((tamanho / 2, tamanho / 2 + 1), "♻", font=fonte(int(tamanho * 0.72), True), fill="white", anchor="mm")
    return img


def retangulo_central(img: np.ndarray, frac: float) -> tuple[int, int, int, int]:
    """Retângulo (x, y, w, h) da fração central da imagem (no mínimo 1 x 1 pixel)."""
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * frac)), max(1, int(w * frac))
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def recorte_central(img: np.ndarray, frac: float) -> np.ndarray:
    x, y, w, h = retangulo_central(img, frac)
    return img[y:y + h, x:x + w]


def contorna_pessoa(seg: Segmentacao, pessoas: list[tuple[int, int, int, int]]) -> bool:
    """O contorno da área toda engoliu uma pessoa (cobre 40% ou mais da caixa dela)? Aí ele não
    mostra o objeto, e o rótulo em cima dele pareceria dizer que a pessoa é orgânica."""
    for x, y, w, h in pessoas:
        if w * h and np.count_nonzero(seg.mascara[y:y + h, x:x + w]) >= 0.4 * w * h:
            return True
    return False


def analise_pesada(img: np.ndarray, frac: float, metodo: str, detector: Detector | None,
                   clf: Classificador, geral: ClassificadorGeral | None, destacar: bool,
                   toda: Decisao) -> tuple[list[Item], Segmentacao | None, dict]:
    """Itens (detector + classificadores) e contornos. Sem itens, segmenta o objeto principal.

    `toda`: decisão para a área analisada, a mesma que o painel mostra.
    Devolve (itens, segmentação do objeto principal, tempos em ms).
    """
    tempos = {}
    x, y, _, _ = retangulo_central(img, frac)
    itens: list[Item] = []
    pessoas: list[tuple[int, int, int, int]] = []
    if detector is not None:
        t0 = time.perf_counter()
        itens, pessoas = identificar(recorte_central(img, frac), detector, clf, geral, toda)
        for it in itens:  # caixas de volta para as coordenadas da imagem inteira
            bx, by, bw, bh = it.caixa
            it.caixa = (bx + x, by + y, bw, bh)
        pessoas = [(px + x, py + y, pw, ph) for px, py, pw, ph in pessoas]
        tempos["Detecção de itens"] = (time.perf_counter() - t0) * 1000
    seg = None
    if destacar:
        t0 = time.perf_counter()
        if itens:
            for it in itens:
                it.seg = segmentar_caixa(img, it.caixa, metodo)
        else:
            seg = segmentar(img, retangulo_central(img, frac) if frac < 1 else None, metodo)
            if seg.contorno is not None and contorna_pessoa(seg, pessoas):
                seg.contorno = seg.bbox = None  # vale como "objeto não localizado"
        tempos["Segmentação"] = (time.perf_counter() - t0) * 1000
    return itens, seg, tempos


def retangulo_arredondado(c: tk.Canvas, x0: float, y0: float, x1: float, y1: float, r: float, **kw) -> None:
    """Retângulo de cantos arredondados num Canvas (o Tk não tem um pronto)."""
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    pontos = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
              x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    c.create_polygon(pontos, smooth=True, **kw)


class Dica:
    """Balão de ajuda que aparece quando o mouse para sobre um controle."""

    def __init__(self, widget: tk.Misc, texto: str):
        self.widget, self.texto = widget, texto
        self.janela: tk.Toplevel | None = None
        self.agendado: str | None = None
        widget.bind("<Enter>", self.agendar, add="+")
        widget.bind("<Leave>", self.esconder, add="+")
        widget.bind("<ButtonPress>", self.esconder, add="+")

    def agendar(self, _evento=None) -> None:
        self.esconder()
        self.agendado = self.widget.after(500, self.mostrar)

    def mostrar(self) -> None:
        self.agendado = None
        x = self.widget.winfo_rootx() + 8
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.janela = tk.Toplevel(self.widget)
        self.janela.wm_overrideredirect(True)
        self.janela.wm_geometry(f"+{x}+{y}")
        tk.Label(self.janela, text=self.texto, justify="left", wraplength=340, bg="#2b2b2b", fg="#f2f2f2",
                 font=(FONTE, 9), padx=10, pady=6, highlightthickness=1,
                 highlightbackground="#4a4a4a").pack()

    def esconder(self, _evento=None) -> None:
        if self.agendado:
            self.widget.after_cancel(self.agendado)
            self.agendado = None
        if self.janela is not None:
            self.janela.destroy()
            self.janela = None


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
    def __init__(self, raiz: tk.Tk, modelo: str, detector: str | None = None, camera: str = "0",
                 tema: str = "escuro", geral: str | None = None):
        self.raiz = raiz
        self.modelo, self.caminho_detector, self.caminho_geral = modelo, detector, geral
        self.clf = Classificador(modelo)
        self.det = Detector(detector) if detector else None
        self.geral = ClassificadorGeral(geral) if geral else None
        # A thread da câmera usa instâncias próprias (a mesma rede não pode rodar em duas threads),
        # carregadas só quando a câmera liga pela primeira vez: o app abre mais rápido.
        self.clf_fundo: Classificador | None = None
        self.det_fundo: Detector | None = None
        self.geral_fundo: ClassificadorGeral | None = None
        self.decisao: Decisao | None = None
        self.media_geral: np.ndarray | None = None

        self.img: np.ndarray | None = None
        self.seg: Segmentacao | None = None
        self.itens: list[Item] = []
        self.tempos_pesada: dict[str, float] = {}
        self.previsao: tuple[str, float] | None = None
        self.ultima_exibicao: tuple | None = None
        self.arquivos: list[Path] = []
        self.indice = -1
        self.agendado: str | None = None
        self.agendado_desenho: str | None = None
        self.tam_visor = (900, 640)
        self.fontes: dict[tuple[int, bool], ImageFont.ImageFont] = {}

        self.camera: Camera | None = None
        self.agendado_camera: str | None = None
        self.ultimo_quadro = 0
        self.media: np.ndarray | None = None
        self.ocupada = False
        self.pesada_nova: tuple | None = None
        self.geracao = 0
        self.seg_miniaturas: Segmentacao | None = None
        self.t_quadro: float | None = None
        self.fps = 0.0

        self.tema = tema if tema in TEMAS else "escuro"
        self.P = TEMAS[self.tema]
        self.pintados: list[tuple[tk.Misc, dict[str, str]]] = []
        if sv_ttk is not None:
            sv_ttk.set_theme(self.P["sv"])
        self.estilo = ttk.Style()
        self.configurar_estilos()

        raiz.title("Recicla.ai")
        raiz.minsize(980, 600)  # cabe em 1024 x 768 e 1280 x 720, resoluções comuns de projetor
        try:
            raiz.state("zoomed")
        except tk.TclError:
            raiz.geometry(f"{int(raiz.winfo_screenwidth() * 0.9)}x{int(raiz.winfo_screenheight() * 0.85)}")
        raiz.protocol("WM_DELETE_WINDOW", self.fechar)
        self.icone = ImageTk.PhotoImage(icone(64))
        raiz.iconphoto(True, self.icone)
        self.pintar(raiz, bg="fundo")
        raiz.columnconfigure(0, weight=1)
        raiz.rowconfigure(3, weight=1)

        self.construir_topo()
        self.construir_barras(camera)
        self.construir_visor()
        self.construir_painel()
        self.construir_etapas()
        self.construir_status()

        raiz.bind("<Left>", self.tecla(lambda: self.navegar(-1)))
        raiz.bind("<Right>", self.tecla(lambda: self.navegar(1)))
        raiz.bind("<space>", self.tecla(self.capturar))
        raiz.bind("<Control-v>", self.tecla(self.colar))
        raiz.bind("<Control-V>", self.tecla(self.colar))
        raiz.bind("<Control-s>", self.tecla(self.salvar))
        raiz.bind("<Control-S>", self.tecla(self.salvar))
        self.atualizar()

    # Construção da interface

    def configurar_estilos(self) -> None:
        # Só para widgets sobre o fundo do tema: com o Sun Valley, o ttk.Label ignora a cor de
        # fundo do estilo. Em cartões, cabeçalho e rodapé o texto é um tk.Label (ver rotulo()).
        s = self.estilo
        s.configure("Fundo.TLabel", foreground=self.P["texto"], font=(FONTE, 10))
        s.configure("Fraco.TLabel", foreground=self.P["texto2"], font=(FONTE, 10))

    def pintar(self, w: tk.Misc, **papeis: str) -> tk.Misc:
        """Aplica cores da paleta (ex.: bg="cartao") e guarda o widget para a troca de tema."""
        self.pintados.append((w, papeis))
        w.configure(**{k: self.P[v] for k, v in papeis.items()})
        return w

    def rotulo(self, pai: tk.Misc, texto: str = "", fundo: str = "cartao", cor: str = "texto",
               tamanho: int = 10, negrito: bool = False, **kw) -> tk.Label:
        """Texto com fundo e cor da paleta, que acompanha a troca de tema."""
        return self.pintar(tk.Label(pai, text=texto, font=(FONTE, tamanho, "bold" if negrito else "normal"),
                                    bd=0, **kw), bg=fundo, fg=cor)

    def cartao(self, pai: tk.Misc, titulo: str | None = None) -> tk.Frame:
        """Caixa com fundo e borda de cartão; `.interno` é o quadro de conteúdo e `.titulo` o título."""
        externo = self.pintar(tk.Frame(pai, highlightthickness=1, bd=0), bg="cartao", highlightbackground="borda")
        interno = self.pintar(tk.Frame(externo, bd=0), bg="cartao")
        interno.pack(fill="both", expand=True, padx=14, pady=(10, 12))
        externo.titulo = None
        if titulo:
            externo.titulo = self.rotulo(interno, titulo.upper(), cor="texto2", tamanho=9, negrito=True)
            externo.titulo.pack(anchor="w", pady=(0, 6))
        externo.interno = interno
        return externo

    def construir_topo(self) -> None:
        topo = self.pintar(tk.Frame(self.raiz, padx=18, pady=10), bg="topo")
        topo.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.icone_topo = ImageTk.PhotoImage(icone(40))
        icone_lbl = self.pintar(tk.Label(topo, image=self.icone_topo, bd=0), bg="topo")
        icone_lbl.pack(side="left")
        nome = self.rotulo(topo, "Recicla.ai", "topo", tamanho=20, negrito=True)
        nome.pack(side="left", padx=(10, 0))
        subtitulo = self.rotulo(topo, "Orgânico, reciclável ou rejeito? Separação de resíduos com visão "
                                "computacional", "topo", "texto2", 11)
        subtitulo.pack(side="left", padx=(14, 0), pady=(6, 0))
        self.botao_tema = self.botao(topo, "", self.alternar_tema)
        self.botao_tema.pack(side="right")
        Dica(self.botao_tema, "Troca entre o tema escuro e o claro (o claro costuma ler melhor em projetor).")
        self.texto_tema()
        modelos = " + ".join(["Classificador da equipe"] + (["geral"] if self.geral else []) +
                             (["detector"] if self.det else []))
        info = self.rotulo(topo, f"{modelos}  ·  OpenCV {cv2.__version__} (cv2.dnn)  ·  CPU", "topo", "texto2", 10)
        info.pack(side="right", padx=(0, 16), pady=(4, 0))
        self.pintar(tk.Frame(self.raiz, height=1), bg="borda").grid(row=0, column=0, columnspan=2, sticky="sew")

        def ajustar(evento: tk.Event) -> None:
            # Em telas estreitas (projetor em 1024 x 768) o subtítulo sai, para não cobrir o resto.
            fixos = sum(w.winfo_reqwidth() for w in (icone_lbl, nome, info, self.botao_tema)) + 90
            cabe = evento.width >= fixos + subtitulo.winfo_reqwidth()
            if cabe and not subtitulo.winfo_manager():
                subtitulo.pack(side="left", padx=(14, 0), pady=(6, 0), after=nome)
            elif not cabe and subtitulo.winfo_manager():
                subtitulo.pack_forget()
        topo.bind("<Configure>", ajustar)

    def construir_barras(self, camera: str) -> None:
        entrada = ttk.Frame(self.raiz, padding=(16, 12, 16, 4))
        entrada.grid(row=1, column=0, columnspan=2, sticky="ew")
        acento = "Accent.TButton" if sv_ttk else "TButton"

        def colocar(w: tk.Misc, dica: str, **pack) -> tk.Misc:
            w.pack(side="left", **pack)
            Dica(w, dica)
            return w

        colocar(self.botao(entrada, "Abrir arquivo", self.escolher, style=acento),
                "Abre uma foto (JPG, PNG, BMP, WEBP, TIFF) ou um vídeo (MP4, AVI, MOV, MKV, WEBM).")
        colocar(self.botao(entrada, "Colar  Ctrl+V", self.colar),
                "Analisa uma imagem copiada (no navegador: botão direito > Copiar imagem) ou um "
                "arquivo copiado no Explorador.", padx=(6, 0))
        colocar(self.botao(entrada, "‹", lambda: self.navegar(-1), width=3),
                "Foto anterior da mesma pasta (seta para a esquerda).", padx=(12, 0))
        colocar(self.botao(entrada, "›", lambda: self.navegar(1), width=3),
                "Próxima foto da mesma pasta (seta para a direita).", padx=(4, 0))
        ttk.Separator(entrada, orient="vertical").pack(side="left", fill="y", padx=10, pady=2)
        ttk.Label(entrada, text="Câmera", style="Fundo.TLabel").pack(side="left")
        self.fonte_camera = tk.StringVar(value=camera)
        campo = colocar(ttk.Entry(entrada, textvariable=self.fonte_camera, width=16),
                        "0, 1... para webcams, ou a URL do vídeo do celular (DroidCam: "
                        "http://IP_DO_CELULAR:4747/video). Enter liga a câmera.", padx=8)
        campo.bind("<Return>", lambda _: self.alternar_camera())
        self.botao_camera = colocar(self.botao(entrada, "Ligar câmera", self.alternar_camera, width=15),
                                    "Classifica o vídeo ao vivo; a resposta é a média dos últimos quadros.")
        self.botao_capturar = colocar(self.botao(entrada, "Capturar  espaço", self.capturar),
                                      "Congela o quadro atual e o analisa como foto.", padx=(6, 0))
        self.botao_capturar.state(["disabled"])
        ttk.Separator(entrada, orient="vertical").pack(side="left", fill="y", padx=10, pady=2)
        colocar(self.botao(entrada, "Salvar  Ctrl+S", self.salvar),
                "Salva a imagem com os contornos e as etiquetas, na resolução original.")

        opcoes = ttk.Frame(self.raiz, padding=(16, 6, 16, 10))
        opcoes.grid(row=2, column=0, columnspan=2, sticky="ew")
        dica_area = ("Parte central da imagem que o app analisa. 100% = imagem inteira; diminua para "
                     "focar num objeto no centro, ignorando o fundo.")
        Dica(ttk.Label(opcoes, text="Área analisada", style="Fundo.TLabel"), dica_area).widget.pack(side="left")
        self.frac = tk.DoubleVar(value=1.0)
        escala = ttk.Scale(opcoes, from_=0.3, to=1.0, variable=self.frac, length=140, takefocus=False,
                           command=lambda _=None: self.atualizar_depois())
        colocar(escala, dica_area, padx=(8, 6))
        self.frac_txt = ttk.Label(opcoes, width=19, style="Fraco.TLabel")
        self.frac_txt.pack(side="left")
        chave = "Switch.TCheckbutton" if sv_ttk else "TCheckbutton"
        self.varios = tk.BooleanVar(value=self.det is not None)
        caixa = colocar(ttk.Checkbutton(opcoes, text="Vários itens", variable=self.varios, style=chave,
                                        command=self.atualizar, takefocus=False),
                        "Um detector (YOLOv8s, Open Images V7) acha e nomeia cada objeto, e o "
                        "classificador decide o material dos que precisam. Desligado, o app dá uma "
                        "resposta só para a área analisada." if self.det else
                        "Indisponível: falta o arquivo models/detector.onnx.", padx=(8, 0))
        if self.det is None:
            caixa.state(["disabled"])
        self.destacar = tk.BooleanVar(value=True)
        colocar(ttk.Checkbutton(opcoes, text="Destacar objeto", variable=self.destacar, style=chave,
                                command=self.atualizar, takefocus=False),
                "Desenha o contorno de cada objeto com segmentação clássica (filtro bilateral, "
                "GrabCut ou Otsu, morfologia, contornos). É só visual: não muda a classificação.",
                padx=(12, 6))
        self.metodo = tk.StringVar(value="GrabCut")
        combo = colocar(ttk.Combobox(opcoes, textvariable=self.metodo, values=list(METODOS),
                                     state="readonly", width=8, takefocus=False),
                        "GrabCut: modelos de cor e corte em grafo; contorno mais fiel, ~100–400 ms.\n"
                        "Otsu: limiar automático pelo histograma; ~10 ms, bom para fundo liso.")
        combo.bind("<<ComboboxSelected>>", lambda _: self.atualizar())
        self.mostrar_etapas = tk.BooleanVar(value=False)
        colocar(ttk.Checkbutton(opcoes, text="Mostrar etapas", variable=self.mostrar_etapas, style=chave,
                                command=self.atualizar, takefocus=False),
                "Mostra as etapas da segmentação: imagem reduzida, filtro bilateral, máscara e "
                "maior contorno.", padx=(12, 0))

    def construir_visor(self) -> None:
        # Ocupa o espaço que sobrar; a imagem acompanha o tamanho da janela.
        self.area = self.pintar(tk.Frame(self.raiz, highlightthickness=1), bg="visor", highlightbackground="borda")
        self.area.grid(row=3, column=0, sticky="nsew", padx=(16, 8))
        self.visor = self.pintar(tk.Label(self.area, bd=0), bg="visor")
        self.visor.place(relx=0.5, rely=0.5, anchor="center")
        self.area.bind("<Configure>", self.ao_redimensionar)

    def construir_painel(self) -> None:
        # O painel rola: em telas baixas (projetor em 1280 x 720 ou 1024 x 768) os cartões não
        # cabem na altura. A barra de rolagem só aparece quando falta espaço.
        caixa = ttk.Frame(self.raiz)
        caixa.grid(row=3, column=1, rowspan=2, sticky="ns", padx=(8, 16))
        self.rolagem = self.pintar(tk.Canvas(caixa, width=LARGURA_PAINEL, height=200, bd=0, highlightthickness=0,
                                             yscrollincrement=20), bg="fundo")
        self.rolagem.pack(side="left", fill="y")
        self.barra_rolagem = ttk.Scrollbar(caixa, orient="vertical", command=self.rolagem.yview)
        self.rolagem.configure(yscrollcommand=self.barra_rolagem.set)
        lado = self.lado = ttk.Frame(self.rolagem)
        self.rolagem.create_window(0, 0, window=lado, anchor="nw", width=LARGURA_PAINEL)
        lado.bind("<Configure>", self.ajustar_rolagem)
        self.rolagem.bind("<Configure>", self.ajustar_rolagem)
        self.raiz.bind_all("<MouseWheel>", self.rolar_painel, add="+")
        largura = LARGURA_PAINEL - 30  # descontando o recuo interno dos cartões

        # Resultado: faixa na cor da classe, com ícone, título e subtítulo.
        # Sem width fixo: no Tk, reconfigurar um Frame com width refaz o pedido de tamanho dele
        # (largura fixa, altura zero) por cima do tamanho dos filhos, e a faixa sumia na câmera.
        self.faixa = tk.Frame(lado, bg=NEUTRO)
        self.faixa.pack(fill="x")
        self.faixa_icone = tk.Label(self.faixa, text=ICONES[None], font=("Segoe UI Symbol", 34),
                                    fg="white", bg=NEUTRO, width=2)
        self.faixa_icone.pack(side="left", padx=(12, 4), pady=12)
        textos = tk.Frame(self.faixa, bg=NEUTRO)
        textos.pack(side="left", fill="x", expand=True, pady=12)
        self.resultado = tk.Label(textos, text="Aguardando", font=(FONTE, 24, "bold"), fg="white",
                                  bg=NEUTRO, anchor="w")
        self.resultado.pack(anchor="w")
        self.subtitulo = tk.Label(textos, text="Abra uma imagem para começar", font=(FONTE, 11),
                                  fg="white", bg=NEUTRO, anchor="w")
        self.subtitulo.pack(anchor="w")
        self.widgets_faixa = (self.faixa, self.faixa_icone, textos, self.resultado, self.subtitulo)

        self.cartao_aviso = self.cartao(lado)
        self.aviso = self.rotulo(self.cartao_aviso.interno, cor="aviso", wraplength=largura, justify="left")
        self.aviso.pack(anchor="w")

        self.cartao_itens = self.cartao(lado, "Itens na imagem")
        self.lista = self.pintar(tk.Canvas(self.cartao_itens.interno, width=largura, height=0,
                                           highlightthickness=0), bg="cartao")
        self.lista.pack(anchor="w")

        self.cartao_descarte = self.cartao(lado, "Onde descartar")
        self.lixeiras = self.pintar(tk.Canvas(self.cartao_descarte.interno, width=largura, height=84,
                                              highlightthickness=0), bg="cartao")
        self.lixeiras.pack(anchor="w")
        self.descarte = self.rotulo(self.cartao_descarte.interno, "—", wraplength=largura, justify="left")
        self.descarte.pack(anchor="w", pady=(8, 0))

        self.cartao_prob = self.cartao(lado, "Probabilidades")
        self.titulo_prob = self.cartao_prob.titulo
        self.barras = self.pintar(tk.Canvas(self.cartao_prob.interno, width=largura, height=58,
                                            highlightthickness=0), bg="cartao")
        self.barras.pack(anchor="w")
        self.linha_geral = self.rotulo(self.cartao_prob.interno, cor="texto2", tamanho=9, wraplength=largura,
                                       justify="left")
        if self.geral is not None:
            self.linha_geral.pack(anchor="w", pady=(4, 0))

        self.cartao_tempos = self.cartao(lado, "Desempenho")
        self.tempos = self.rotulo(self.cartao_tempos.interno, "—", cor="texto2", tamanho=9, justify="left")
        self.tempos.pack(anchor="w")
        self.aviso_seg = self.rotulo(self.cartao_tempos.interno, cor="aviso", tamanho=9, wraplength=largura,
                                     justify="left")
        self.aviso_seg.pack(anchor="w")

        self.ordem_cartoes = [self.cartao_aviso, self.cartao_itens, self.cartao_descarte,
                              self.cartao_prob, self.cartao_tempos]
        self.cartoes_visiveis: list[tk.Frame] | None = None

    def ajustar_rolagem(self, _evento=None) -> None:
        """Atualiza a área rolável do painel e mostra a barra só quando o conteúdo não cabe."""
        alto = self.lado.winfo_reqheight()
        self.rolagem.configure(scrollregion=(0, 0, LARGURA_PAINEL, alto))
        precisa = alto > self.rolagem.winfo_height() + 1
        if precisa and not self.barra_rolagem.winfo_manager():
            self.barra_rolagem.pack(side="left", fill="y", padx=(4, 0))
        elif not precisa and self.barra_rolagem.winfo_manager():
            self.barra_rolagem.pack_forget()
            self.rolagem.yview_moveto(0)

    def rolar_painel(self, evento: tk.Event) -> None:
        """Roda do mouse sobre o painel (em qualquer cartão dele) rola o painel."""
        w = self.raiz.winfo_containing(evento.x_root, evento.y_root)
        base = str(self.rolagem)
        if w is not None and (str(w) == base or str(w).startswith(base + ".")) and self.barra_rolagem.winfo_manager():
            self.rolagem.yview_scroll(-3 if evento.delta > 0 else 3, "units")

    def construir_etapas(self) -> None:
        self.etapas = ttk.Frame(self.raiz, padding=(16, 10, 8, 0))
        self.etapas.grid(row=4, column=0, sticky="ew")
        self.etapas.grid_remove()
        self.titulo_etapas = ttk.Label(self.etapas, text="", style="Fundo.TLabel", font=(FONTE, 10, "bold"))
        self.titulo_etapas.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))
        self.miniaturas: list[tuple[tk.Label, ttk.Label]] = []
        self.fotos_etapas: list[ImageTk.PhotoImage] = []
        for i in range(4):
            c = self.cartao(self.etapas)
            c.grid(row=1, column=i, padx=(0, 10), sticky="n")
            img = self.pintar(tk.Label(c.interno, bd=0), bg="cartao")
            img.pack()
            txt = self.rotulo(c.interno, cor="texto2", tamanho=9)
            txt.pack(anchor="w", pady=(6, 0))
            self.miniaturas.append((img, txt))

    def construir_status(self) -> None:
        self.pintar(tk.Frame(self.raiz, height=1), bg="borda").grid(row=5, column=0, columnspan=2, sticky="ew",
                                                                   pady=(10, 0))
        barra = self.pintar(tk.Frame(self.raiz, padx=16, pady=5), bg="topo")
        barra.grid(row=6, column=0, columnspan=2, sticky="ew")
        self.rotulo(barra, "CCC309 – PIVC  ·  UPF 2026/2", "topo", "texto2", 9).pack(side="right")
        self.rotulo(barra, "Ctrl+V colar   ·   Ctrl+S salvar   ·   espaço capturar   ·   ← → fotos",
                    "topo", "texto2", 9).pack(side="right", padx=(0, 28))
        # width=1 e expand: um nome de arquivo ou URL comprida é cortado em vez de alargar a janela,
        # e os atalhos à direita continuam visíveis em telas estreitas.
        self.nome_arquivo = self.rotulo(barra, "Nenhuma imagem", "topo", width=1, anchor="w")
        self.nome_arquivo.pack(side="left", fill="x", expand=True)

    def texto_tema(self) -> None:
        self.botao_tema.config(text="☀  Tema claro" if self.tema == "escuro" else "☾  Tema escuro")

    def alternar_tema(self) -> None:
        self.tema = "claro" if self.tema == "escuro" else "escuro"
        self.P = TEMAS[self.tema]
        if sv_ttk is not None:
            sv_ttk.set_theme(self.P["sv"])
        self.configurar_estilos()
        for w, papeis in self.pintados:
            w.configure(**{k: self.P[v] for k, v in papeis.items()})
        self.texto_tema()
        self.seg_miniaturas = None
        if self.ultima_exibicao is not None:
            self.exibir(*self.ultima_exibicao)
        else:
            self.mostrar_vazio()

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

    def fonte_px(self, tamanho: int, simbolos: bool = False) -> ImageFont.ImageFont:
        if (tamanho, simbolos) not in self.fontes:
            self.fontes[tamanho, simbolos] = fonte(tamanho, simbolos)
        return self.fontes[tamanho, simbolos]

    # Fontes de imagem: arquivo, área de transferência ou câmera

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
            self.alternar_camera(str(p))  # o campo da câmera continua com a webcam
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

    def alternar_camera(self, arquivo_video: str | None = None) -> None:
        """Liga ou desliga a câmera do campo; com `arquivo_video`, toca esse vídeo no lugar dela."""
        if self.camera is not None:
            self.desligar_camera()
            self.nome_arquivo.config(text="Câmera desligada")
            return
        fonte_video = arquivo_video or self.fonte_camera.get().strip() or "0"
        anterior = self.nome_arquivo.cget("text")
        self.nome_arquivo.config(text=f"Abrindo a câmera {fonte_video}...")
        self.raiz.config(cursor="watch")
        self.raiz.update_idletasks()
        try:
            if self.clf_fundo is None:
                self.clf_fundo = Classificador(self.modelo)
                self.det_fundo = Detector(self.caminho_detector) if self.caminho_detector else None
                self.geral_fundo = ClassificadorGeral(self.caminho_geral) if self.caminho_geral else None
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
        self.seg, self.itens, self.media, self.media_geral, self.ultimo_quadro = None, [], None, None, 0
        self.tempos_pesada, self.t_quadro, self.fps = {}, None, 0.0
        self.geracao += 1
        self.botao_camera.config(text="Parar vídeo" if self.camera.arquivo else "Desligar câmera")
        self.botao_capturar.state(["!disabled"])
        self.nome_arquivo.config(text=f"●  {Path(fonte_video).name} (vídeo)" if self.camera.arquivo
                                 else f"●  Câmera {fonte_video} ao vivo")
        self.quadro_camera()

    def desligar_camera(self) -> None:
        if self.camera is None:
            return
        self.camera.fechar()
        self.camera = None
        if self.agendado_camera:
            self.raiz.after_cancel(self.agendado_camera)
            self.agendado_camera = None
        self.geracao += 1  # descarta a análise que ainda estiver rodando
        self.media = self.media_geral = None
        self.botao_camera.config(text="Ligar câmera")
        self.botao_capturar.state(["disabled"])

    def capturar(self) -> None:
        """Congela o quadro atual e o analisa como foto: análise completa e sem média."""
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
        """Ao arrastar o controle deslizante, espera ele parar: a análise leva centenas de ms."""
        self.mostrar_frac()
        if self.agendado:
            self.raiz.after_cancel(self.agendado)
        self.agendado = self.raiz.after(150, self.atualizar)

    def mostrar_frac(self) -> float:
        frac = round(self.frac.get(), 2)
        self.frac_txt.config(text="100% (imagem inteira)" if frac >= 1 else f"{frac:.0%} (centro)")
        return frac

    def atualizar(self, ao_vivo: bool = False) -> None:
        self.agendado = None
        frac = self.mostrar_frac()
        if self.img is None:
            self.mostrar_vazio()
            self.exibir_vazio()
            return
        if self.camera is not None and not ao_vivo:
            return  # com a câmera ligada, o próximo quadro já usa as opções novas
        try:
            if not ao_vivo:
                self.raiz.config(cursor="watch")
                self.raiz.update_idletasks()
            self.analisar(frac, ao_vivo)
        except Exception as e:  # entrada inesperada: avisa em vez de deixar a tela pela metade
            if ao_vivo:
                self.nome_arquivo.config(text=f"Erro ao analisar o quadro: {e}")
            else:
                messagebox.showerror("Recicla.ai", f"Não consegui analisar esta imagem:\n{e}")
        finally:
            if not ao_vivo:
                self.raiz.config(cursor="")

    def analisar(self, frac: float, ao_vivo: bool) -> None:
        """Classifica a área analisada, procura os itens, segmenta e atualiza a tela."""
        if ao_vivo:
            agora = time.perf_counter()
            if self.t_quadro is not None:
                inst = 1 / max(agora - self.t_quadro, 1e-3)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            self.t_quadro = agora

        t0 = time.perf_counter()
        area = recorte_central(self.img, frac)
        probs = self.clf.probabilidades(area)
        p_geral = self.geral.probabilidades(area) if self.geral else None
        t_clf = (time.perf_counter() - t0) * 1000
        if ao_vivo:
            self.media = probs if self.media is None else SUAVIZACAO * probs + (1 - SUAVIZACAO) * self.media
            probs = self.media
            if p_geral is not None:
                self.media_geral = (p_geral if self.media_geral is None else
                                    SUAVIZACAO * p_geral + (1 - SUAVIZACAO) * self.media_geral)
                p_geral = self.media_geral
        self.decisao = decidir(probs, self.clf.nomes, p_geral)
        self.previsao = (self.decisao.classe, self.decisao.confianca)

        metodo = METODOS[self.metodo.get()]
        if ao_vivo:
            self.analisar_em_segundo_plano(self.img, frac, metodo, self.decisao)
        else:
            detector = self.det if self.varios.get() else None
            self.itens, self.seg, self.tempos_pesada = analise_pesada(
                self.img, frac, metodo, detector, self.clf, self.geral, self.destacar.get(), self.decisao)
        self.exibir(probs, t_clf, ao_vivo)

    def analisar_em_segundo_plano(self, img: np.ndarray, frac: float, metodo: str, toda: Decisao) -> None:
        """Na câmera, detecção e segmentação rodam numa thread (levam centenas de ms) e a tela
        mostra o resultado do último quadro já analisado."""
        nova, self.pesada_nova = self.pesada_nova, None
        if nova is not None and nova[0] == self.geracao:
            _, self.itens, self.seg, self.tempos_pesada = nova
        if self.ocupada:
            return
        self.ocupada = True
        geracao = self.geracao
        detector = self.det_fundo if self.varios.get() else None
        destacar = self.destacar.get()

        def tarefa() -> None:
            try:
                self.pesada_nova = (geracao, *analise_pesada(img, frac, metodo, detector, self.clf_fundo,
                                                             self.geral_fundo, destacar, toda))
            finally:
                self.ocupada = False

        threading.Thread(target=tarefa, daemon=True).start()

    # Painel

    def mostrar_cartoes(self, visiveis: list[tk.Frame]) -> None:
        """Mostra só os cartões pedidos, na ordem fixa (só mexe no layout se algo mudou)."""
        if visiveis == self.cartoes_visiveis:
            return
        self.cartoes_visiveis = visiveis
        for c in self.ordem_cartoes:
            c.pack_forget()
        for c in self.ordem_cartoes:
            if c in visiveis:
                c.pack(fill="x", pady=(10, 0))

    def pintar_faixa(self, cor: str, icone_txt: str, titulo: str, sub: str) -> None:
        # Só reconfigura o que mudou: na câmera isto roda a cada quadro.
        if self.faixa.cget("bg") != cor:
            for w in self.widgets_faixa:
                w.config(bg=cor)
        for w, texto in ((self.faixa_icone, icone_txt), (self.resultado, titulo), (self.subtitulo, sub)):
            if w.cget("text") != texto:
                w.config(text=texto)

    def exibir_vazio(self) -> None:
        self.pintar_faixa(NEUTRO, ICONES[None], "Aguardando", "Abra uma imagem para começar")
        self.mostrar_cartoes([self.cartao_descarte])
        self.descarte.config(text="Cada resíduo vai para uma lixeira. O app indica qual.")
        self.desenhar_lixeiras(set())

    def exibir(self, probs: np.ndarray, t_clf: float, ao_vivo: bool) -> None:
        self.ultima_exibicao = (probs, t_clf, ao_vivo)
        nome, conf = self.previsao
        if self.itens:
            classes = {it.classe for it in self.itens}
            n = len(self.itens)
            if n == 1:
                it = self.itens[0]
                cor, icone_txt, titulo = CORES[it.classe], ICONES[it.classe], ROTULOS[it.classe]
                sub = f"{it.nome if it.identificado else 'Item não identificado'}  ·  confiança {it.confianca:.0%}"
            elif len(classes) == 1:
                classe = next(iter(classes))
                cor, icone_txt, titulo = CORES[classe], ICONES[classe], ROTULOS[classe]
                sub = f"{n} itens, todos {PLURAIS[classe][1]}"
            else:
                contagem = [(c, sum(it.classe == c for it in self.itens)) for c in ROTULOS]
                cor, icone_txt, titulo = MISTO, ICONES["misto"], f"{n} itens"
                sub = "  ·  ".join(f"{k} {PLURAIS[c][k > 1]}" for c, k in contagem if k) + "  ·  separe"
            if len(classes) == 1:
                descarte = DESCARTE[next(iter(classes))]
            else:
                partes = [DESCARTE_MISTO[c] for c in ROTULOS if c in classes]
                descarte = f"Separe os itens antes de descartar: {', '.join(partes[:-1])} e {partes[-1]}."
            itens_baixos = sorted({it.nome.lower() if it.identificado else "item não identificado"
                                   for it in self.itens if round(it.confianca, 2) <
                                   (LIMIAR_DETECTOR if it.pelo_objeto else LIMIAR_CONFIANCA)})
            aviso = (f"Confiança baixa em: {', '.join(itens_baixos)}. Aproxime o objeto ou confira "
                     "a resposta." if itens_baixos else "")
            self.titulo_prob.config(text="CLASSIFICADOR DA EQUIPE  ·  ÁREA ANALISADA")
        else:
            d = self.decisao
            limiar = LIMIAR_DETECTOR if d.fonte == "geral" else LIMIAR_CONFIANCA
            baixa = round(conf, 2) < limiar  # pelo valor exibido: "85% (baixa)" confundiria
            classes = {nome}
            cor, icone_txt, titulo = CORES.get(nome, NEUTRO), ICONES.get(nome, ICONES[None]), ROTULOS.get(nome, nome)
            sub = (f"{d.nome}  ·  confiança {conf:.0%}" if d.nome else f"Confiança {conf:.0%}") + (
                "  ·  baixa" if baixa else "")
            descarte = DESCARTE.get(nome, "—")
            aviso = ("" if not baixa else
                     "Confiança baixa: o modelo não tem certeza. Aproxime o objeto ou diminua a área "
                     "analisada. Rejeitos (papel higiênico, fralda, guardanapo sujo) não são "
                     "recicláveis: vão no lixo comum.")
            self.titulo_prob.config(text="CLASSIFICADOR DA EQUIPE")
        if ao_vivo:
            aviso = ""  # ao vivo ele piscaria e faria o painel pular; a faixa já diz "baixa"
        self.pintar_faixa(cor, icone_txt, titulo, sub)
        self.aviso.config(text=aviso)
        self.descarte.config(text=descarte)
        self.desenhar_lixeiras(classes)
        self.desenhar_barras(probs)
        if self.geral is not None:
            self.linha_geral.config(text=self.texto_geral())
        if self.itens:
            self.desenhar_lista()
        self.aviso_seg.config(text="Objeto não localizado; classificação feita na área analisada."
                              if not self.itens and self.seg is not None and self.seg.contorno is None else "")
        linhas = [f"{k}: {v:.0f} ms" for k, v in self.tempos_pesada.items()]
        linhas.append(f"Classificação: {t_clf:.1f} ms")
        if ao_vivo and self.fps:
            linhas.append(f"Vídeo: {self.fps:.0f} quadros/s")
        self.tempos.config(text="\n".join(linhas))
        visiveis = ([self.cartao_aviso] if aviso else []) + ([self.cartao_itens] if self.itens else []) + [
            self.cartao_descarte, self.cartao_prob, self.cartao_tempos]
        self.mostrar_cartoes(visiveis)
        self.mostrar()
        self.mostrar_miniaturas()

    def texto_geral(self) -> str:
        """O que o classificador geral achou da área analisada (aparece abaixo das barras)."""
        d = self.decisao
        if d.fonte == "geral":
            objeto = d.nome.lower() if d.nome else ("um alimento" if d.classe == "organico" else "uma embalagem")
            return f"Classificador geral (ImageNet): reconheceu {objeto} ({d.confianca:.0%}); a resposta vem dele."
        return ("Classificador geral (ImageNet): nenhum alimento ou embalagem com segurança; vale o "
                "classificador da equipe.")

    def desenhar_lista(self) -> None:
        """Uma linha por item: bolinha na cor da classe, nome e uma etiqueta com classe e confiança."""
        P, c, maximo = self.P, self.lista, 6
        largura = int(c.cget("width"))
        c.delete("all")
        linhas = self.itens[:maximo]
        for k, it in enumerate(linhas):
            y = 16 + 32 * k
            cor = CORES[it.classe]
            c.create_oval(2, y - 6, 14, y + 6, fill=cor, outline="")
            if it.identificado:
                c.create_text(24, y, text=it.nome, anchor="w", fill=P["texto"], font=(FONTE, 11, "bold"))
            else:  # o detector achou o objeto mas não tem certeza do que é: não chuta o nome
                c.create_text(24, y, text=it.nome, anchor="w", fill=P["texto2"], font=(FONTE, 11, "italic"))
            etiqueta = f"{ROTULOS[it.classe]}  {it.confianca:.0%}"
            tw = 9 * len(etiqueta) + 8
            retangulo_arredondado(c, largura - tw, y - 12, largura - 2, y + 12, 12, fill=cor, outline="")
            c.create_text(largura - 2 - tw / 2, y, text=etiqueta, fill="white", font=(FONTE, 9, "bold"))
        if len(self.itens) > maximo:
            c.create_text(24, 16 + 32 * maximo, text=f"+ {len(self.itens) - maximo} itens", anchor="w",
                          fill=P["texto2"], font=(FONTE, 10))
        c.config(height=32 * (len(linhas) + (len(self.itens) > maximo)) + 2)

    def desenhar_lixeiras(self, classes: set[str]) -> None:
        """As cinco lixeiras da coleta seletiva; as que servem para o resultado ficam acesas."""
        P, c = self.P, self.lixeiras
        largura = int(c.cget("width"))
        c.delete("all")
        passo = largura / len(LIXEIRAS)
        for k, (classe, nome, cor) in enumerate(LIXEIRAS):
            acesa = classe in classes
            cx = passo * k + passo / 2
            preenchimento = cor if acesa else P["apagado"]
            c.create_rectangle(cx - 19, 8, cx + 19, 14, fill=preenchimento, outline="")       # tampa
            c.create_rectangle(cx - 6, 4, cx + 6, 8, fill=preenchimento, outline="")          # alça
            c.create_polygon(cx - 16, 16, cx + 16, 16, cx + 13, 54, cx - 13, 54,
                             fill=preenchimento, outline="")                                    # corpo
            for dx in (-6, 0, 6):                                                             # frisos
                c.create_line(cx + dx, 22, cx + dx * 0.8, 48, fill=P["cartao"], width=2)
            c.create_text(cx, 70, text=nome, fill=P["texto"] if acesa else P["texto2"],
                          font=(FONTE, 9, "bold" if acesa else "normal"))

    def desenhar_barras(self, probs: np.ndarray) -> None:
        P, c = self.P, self.barras
        largura = int(c.cget("width"))
        c.delete("all")
        x0, x1 = 84, largura - 46
        for k, (nome, p) in enumerate(zip(self.clf.nomes, probs)):
            y = 14 + 28 * k
            c.create_text(0, y, text=ROTULOS.get(nome, nome), anchor="w", fill=P["texto"], font=(FONTE, 10))
            retangulo_arredondado(c, x0, y - 6, x1, y + 6, 6, fill=P["trilho"], outline="")
            if p > 0.005:
                retangulo_arredondado(c, x0, y - 6, x0 + max(12, (x1 - x0) * float(p)), y + 6, 6,
                                      fill=CORES.get(nome, NEUTRO), outline="")
            c.create_text(largura, y, text=f"{float(p):.0%}", anchor="e", fill=P["texto"], font=(FONTE, 10, "bold"))

    # Imagem

    def ao_redimensionar(self, evento: tk.Event) -> None:
        tam = (max(evento.width - 6, 160), max(evento.height - 6, 120))
        if tam == self.tam_visor:
            return
        self.tam_visor = tam
        if self.agendado_desenho:
            self.raiz.after_cancel(self.agendado_desenho)
        self.agendado_desenho = self.raiz.after(60, self.redesenhar)

    def redesenhar(self) -> None:
        self.agendado_desenho = None
        if self.img is None:
            self.mostrar_vazio()
        elif self.camera is None:  # com a câmera, o próximo quadro já sai no tamanho novo
            self.mostrar()

    def mostrar_vazio(self) -> None:
        w, h = self.tam_visor
        imagem = Image.new("RGB", (w, h), self.P["visor"])
        d = ImageDraw.Draw(imagem)
        d.ellipse((w / 2 - 56, h / 2 - 130, w / 2 + 56, h / 2 - 18), fill=CORES["reciclavel"])
        d.text((w / 2, h / 2 - 72), "♻", font=self.fonte_px(80, True), fill="white", anchor="mm")
        d.text((w / 2, h / 2 + 24), "Abra um arquivo, cole uma imagem (Ctrl+V) ou ligue a câmera",
               font=self.fonte_px(22), fill=(235, 235, 235), anchor="mm")
        d.text((w / 2, h / 2 + 60), "Fotos, vídeos, webcam ou celular (DroidCam). Vários itens na mesma imagem.",
               font=self.fonte_px(15), fill=(150, 150, 150), anchor="mm")
        self.foto = ImageTk.PhotoImage(imagem)
        self.visor.config(image=self.foto)

    def mostrar(self) -> None:
        self.foto = ImageTk.PhotoImage(self.renderizar(self.tam_visor))
        self.visor.config(image=self.foto)

    def salvar(self) -> None:
        """Salva o resultado (imagem com área, contornos e etiquetas) na resolução original."""
        if self.img is None:
            messagebox.showinfo("Recicla.ai", "Abra uma imagem antes de salvar.")
            return
        caminho = filedialog.asksaveasfilename(
            title="Salvar resultado", defaultextension=".png",
            initialfile=f"recicla_{time.strftime('%Y%m%d_%H%M%S')}.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")])
        if not caminho:
            return
        try:
            self.renderizar(None).save(caminho)
        except (OSError, ValueError) as e:
            messagebox.showerror("Recicla.ai", f"Não consegui salvar:\n{e}")
            return
        self.nome_arquivo.config(text=f"Resultado salvo em {caminho}")

    def renderizar(self, tamanho: tuple[int, int] | None) -> Image.Image:
        """Imagem com a área analisada, os contornos e as etiquetas. Com `tamanho`, cabe nele (o
        visor); sem, fica na resolução original (para salvar), com traços e letras proporcionais."""
        frac = round(self.frac.get(), 2)
        rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        escala = 1.0 if tamanho is None else min(tamanho[0] / w, tamanho[1] / h)
        if escala != 1.0:
            interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (max(1, int(w * escala)), max(1, int(h * escala))), interpolation=interp)
        h2, w2 = rgb.shape[:2]
        espessura = max(2, round(min(h2, w2) / 200))
        if frac < 1:
            ch, cw = int(h2 * frac), int(w2 * frac)
            y, x = (h2 - ch) // 2, (w2 - cw) // 2
            escuro = (rgb * 0.45).astype(np.uint8)
            escuro[y:y + ch, x:x + cw] = rgb[y:y + ch, x:x + cw]
            rgb = escuro
            cv2.rectangle(rgb, (x, y), (x + cw, y + ch), (255, 255, 255), espessura)

        rotulos = []
        if self.itens:
            for it in self.itens:
                cor = hex_para_rgb(CORES[it.classe])
                bx, by, bw, bh = (int(v * escala) for v in it.caixa)
                if it.seg is not None and it.seg.contorno is not None:
                    pontos = np.round(it.seg.contorno * escala).astype(np.int32)
                    cv2.drawContours(rgb, [pontos], -1, cor, espessura + 1, cv2.LINE_AA)
                    if it.principal:  # a caixa dele é a imagem toda; o rótulo vai no contorno
                        bx, by = (int(v * escala) for v in it.seg.bbox[:2])
                elif it.principal:
                    continue  # sem contorno não há onde desenhar; ele aparece na lista do painel
                else:
                    cv2.rectangle(rgb, (bx, by), (bx + bw, by + bh), cor, espessura, cv2.LINE_AA)
                nome_item = f"{it.nome} · " if it.identificado else ""
                rotulos.append((f"{nome_item}{ROTULOS[it.classe]} {it.confianca:.0%}", cor, bx, by))
        elif self.seg is not None and self.seg.contorno is not None and self.previsao is not None:
            nome, conf = self.previsao
            cor = hex_para_rgb(CORES.get(nome, NEUTRO))
            pontos = np.round(self.seg.contorno * escala).astype(np.int32)
            cv2.drawContours(rgb, [pontos], -1, cor, espessura + 1, cv2.LINE_AA)
            bx, by, _, _ = self.seg.bbox
            objeto = f"{self.decisao.nome} · " if self.decisao and self.decisao.nome else ""
            rotulos.append((f"{objeto}{ROTULOS.get(nome, nome)} {conf:.0%}", cor, int(bx * escala), int(by * escala)))

        imagem = Image.fromarray(rgb)
        f = self.fonte_px(int(np.clip(min(h2, w2) / 28, 14, 24 if tamanho else 120)))
        ocupados: list[tuple[int, int, int, int]] = []
        for rotulo in rotulos:
            self.escrever_rotulo(imagem, f, *rotulo, ocupados)
        return imagem

    @staticmethod
    def escrever_rotulo(imagem: Image.Image, f: ImageFont.ImageFont, texto: str, cor: tuple[int, int, int],
                        x: int, y: int, ocupados: list[tuple[int, int, int, int]]) -> None:
        """Etiqueta arredondada na cor da classe, logo acima da caixa (ou dentro dela). Se cair em
        cima de outra etiqueta, desce até achar lugar livre."""
        d = ImageDraw.Draw(imagem)
        esq, topo, dir_, base = d.textbbox((0, 0), texto, font=f)
        lw, lh = dir_ - esq + 16, base - topo + 10
        x = min(max(x, 0), max(0, imagem.width - lw))
        candidatos = [y - lh - 2] + [y + 2 + k * (lh + 3) for k in range(8)]
        livres = [c for c in candidatos if 0 <= c <= imagem.height - lh and not any(
            x < ox1 and ox0 < x + lw and c < oy1 and oy0 < c + lh for ox0, oy0, ox1, oy1 in ocupados)]
        y = livres[0] if livres else max(0, min(y, imagem.height - lh))
        ocupados.append((x, y, x + lw, y + lh))
        d.rounded_rectangle((x, y, x + lw, y + lh), radius=lh // 2, fill=cor)
        d.text((x + 8 - esq, y + 5 - topo), texto, font=f, fill=(255, 255, 255))

    def mostrar_miniaturas(self) -> None:
        item = next((it for it in self.itens if it.seg is not None), None)
        seg = item.seg if item else self.seg
        if not (self.mostrar_etapas.get() and seg is not None):
            self.etapas.grid_remove()
            self.seg_miniaturas = None
            return
        if seg is self.seg_miniaturas:
            return  # na câmera, as etapas só mudam quando chega uma segmentação nova
        self.seg_miniaturas = seg
        self.titulo_etapas.config(text="Etapas da segmentação" + (f"  ·  {item.nome}" if item else ""))
        nomes = ["1. Original (reduzida)", "2. Filtro bilateral", f"3. Máscara ({self.metodo.get()} + morfologia)",
                 "4. Maior contorno"]
        self.fotos_etapas = []
        for (rotulo_img, rotulo_txt), etapa, nome in zip(self.miniaturas, seg.etapas.values(), nomes):
            h, w = etapa.shape[:2]
            escala = min(MINIATURA[0] / w, MINIATURA[1] / h)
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
    p.add_argument("--detector", default=str(RAIZ / "models" / "detector.onnx"),
                   help="YOLO de detecção em ONNX (Open Images V7 ou COCO); sem ele, o app analisa só a "
                        "imagem toda")
    p.add_argument("--geral", default=str(RAIZ / "models" / "geral.onnx"),
                   help="Classificador geral (YOLO11s-cls, ImageNet) em ONNX; sem ele, só o classificador da equipe "
                        "decide a categoria")
    p.add_argument("--camera", help="Liga a câmera ao abrir: índice (0, 1...) ou URL do vídeo (ex.: DroidCam)")
    p.add_argument("--tema", choices=list(TEMAS), default="escuro")
    a = p.parse_args()
    raiz = tk.Tk()
    if not Path(a.modelo).exists():
        raiz.withdraw()
        msg = f"Modelo não encontrado:\n{a.modelo}\n\nBaixe o binario.onnx e coloque na pasta models/ (veja o README)."
        messagebox.showerror("Recicla.ai", msg)
        sys.exit(msg)
    detector = a.detector if Path(a.detector).exists() else None
    if detector is None:
        print(f"Detector não encontrado ({a.detector}): \"Vários itens\" fica desativado.", file=sys.stderr)
    geral = a.geral if Path(a.geral).exists() else None
    if geral is None:
        print(f"Classificador geral não encontrado ({a.geral}): só o da equipe decide.", file=sys.stderr)
    app = App(raiz, a.modelo, detector, a.camera or "0", a.tema, geral)
    if a.camera is not None:
        raiz.after(100, app.alternar_camera)
    raiz.mainloop()


if __name__ == "__main__":
    main()
