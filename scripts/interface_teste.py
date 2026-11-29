"""Interface de teste: escolha uma imagem e veja se o classificador a considera orgânica ou reciclável.

Uso:
    python scripts/interface_teste.py
    python scripts/interface_teste.py --modelo caminho/outro_modelo.onnx

Botões: "Escolher imagem", "<" e ">" percorrem as outras imagens da mesma pasta.
"Usar só o centro" classifica apenas a região dentro do retângulo.
"Destacar objeto" localiza o objeto com src/segmentacao.py (GrabCut ou Otsu) e desenha o
contorno com o rótulo previsto. É só visual: a classificação não muda.
"Mostrar etapas" exibe abaixo da imagem as etapas da segmentação.
"""

from __future__ import annotations

import argparse
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.classificador import Classificador  # noqa: E402
from src.segmentacao import Segmentacao, segmentar  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LIMIAR_CONFIANCA = 0.85
VISOR = (640, 480)
MINIATURA = 200
CORES = {"organico": "#7a4a1e", "reciclavel": "#0a7f5a"}  # marrom: orgânico (CONAMA 275/2001)
ROTULOS = {"organico": "Orgânico", "reciclavel": "Reciclável"}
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


def retangulo_central(img: np.ndarray, frac: float) -> tuple[int, int, int, int]:
    """Retângulo (x, y, w, h) da fração central da imagem."""
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def recorte_central(img: np.ndarray, frac: float) -> np.ndarray:
    x, y, w, h = retangulo_central(img, frac)
    return img[y:y + h, x:x + w]


class App:
    def __init__(self, raiz: tk.Tk, modelo: str):
        self.raiz = raiz
        self.clf = Classificador(modelo)
        self.img: np.ndarray | None = None
        self.seg: Segmentacao | None = None
        self.previsao: tuple[str, float] | None = None
        self.arquivos: list[Path] = []
        self.indice = -1
        self.agendado: str | None = None
        self.fonte = fonte(16)

        raiz.title("Recicla.ai - teste do classificador")
        raiz.configure(padx=12, pady=12)

        barra = ttk.Frame(raiz)
        barra.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Button(barra, text="Escolher imagem...", command=self.escolher).pack(side="left")
        ttk.Button(barra, text="<", width=3, command=lambda: self.navegar(-1)).pack(side="left", padx=(8, 0))
        ttk.Button(barra, text=">", width=3, command=lambda: self.navegar(1)).pack(side="left")
        self.usar_centro = tk.BooleanVar(value=True)
        ttk.Checkbutton(barra, text="Usar só o centro", variable=self.usar_centro,
                        command=self.atualizar).pack(side="left", padx=(16, 4))
        self.frac = tk.DoubleVar(value=0.6)
        ttk.Scale(barra, from_=0.3, to=1.0, variable=self.frac, length=120,
                  command=lambda _=None: self.atualizar_depois()).pack(side="left")
        self.frac_txt = ttk.Label(barra, width=5)
        self.frac_txt.pack(side="left")
        self.destacar = tk.BooleanVar(value=True)
        ttk.Checkbutton(barra, text="Destacar objeto", variable=self.destacar,
                        command=self.atualizar).pack(side="left", padx=(16, 4))
        self.metodo = tk.StringVar(value="GrabCut")
        combo = ttk.Combobox(barra, textvariable=self.metodo, values=list(METODOS),
                             state="readonly", width=8)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda _: self.atualizar())
        self.mostrar_etapas = tk.BooleanVar(value=False)
        ttk.Checkbutton(barra, text="Mostrar etapas", variable=self.mostrar_etapas,
                        command=self.atualizar).pack(side="left", padx=(16, 0))

        self.foto = ImageTk.PhotoImage(Image.new("RGB", VISOR, "#222222"))
        self.visor = tk.Label(raiz, bg="#222", image=self.foto, width=VISOR[0], height=VISOR[1])
        self.visor.grid(row=1, column=0, sticky="n")
        self.nome_arquivo = ttk.Label(raiz, text="Nenhuma imagem", foreground="#666")
        self.nome_arquivo.grid(row=2, column=0, sticky="w", pady=(4, 0))

        lado = ttk.Frame(raiz, width=260)
        lado.grid(row=1, column=1, sticky="n", padx=(16, 0))
        self.resultado = tk.Label(lado, text="—", font=("Segoe UI", 26, "bold"), width=13, anchor="w")
        self.resultado.pack(anchor="w")
        self.confianca = ttk.Label(lado, text="", font=("Segoe UI", 12))
        self.confianca.pack(anchor="w")
        self.aviso = ttk.Label(lado, text="", foreground="#b35c00", wraplength=250)
        self.aviso.pack(anchor="w", pady=(4, 12))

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

        self.aviso_seg = ttk.Label(lado, text="", foreground="#b35c00", wraplength=250)
        self.aviso_seg.pack(anchor="w", pady=(12, 0))
        self.tempos = ttk.Label(lado, text="", foreground="#666")
        self.tempos.pack(anchor="w", pady=(4, 0))

        self.etapas = ttk.Frame(raiz)
        self.etapas.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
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

        raiz.bind("<Left>", lambda _: self.navegar(-1))
        raiz.bind("<Right>", lambda _: self.navegar(1))
        self.atualizar()

    def escolher(self) -> None:
        caminho = filedialog.askopenfilename(
            title="Escolha uma imagem",
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos os arquivos", "*.*")])
        if caminho:
            p = Path(caminho)
            self.arquivos = sorted(f for f in p.parent.iterdir() if f.suffix.lower() in EXT)
            self.indice = self.arquivos.index(p) if p in self.arquivos else 0
            self.carregar(p)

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
        self.nome_arquivo.config(text=f"{caminho.name}{pos}")
        self.atualizar()

    def atualizar_depois(self) -> None:
        """Ao arrastar o controle deslizante, espera ele parar: o GrabCut leva centenas de ms."""
        self.frac_txt.config(text=f"{round(self.frac.get(), 2):.0%}" if self.usar_centro.get() else "")
        if self.agendado:
            self.raiz.after_cancel(self.agendado)
        self.agendado = self.raiz.after(150, self.atualizar)

    def atualizar(self) -> None:
        self.agendado = None
        frac = round(self.frac.get(), 2)
        self.frac_txt.config(text=f"{frac:.0%}" if self.usar_centro.get() else "")
        if self.img is None:
            return

        t0 = time.perf_counter()
        entrada = recorte_central(self.img, frac) if self.usar_centro.get() else self.img
        probs = self.clf.probabilidades(entrada)
        t_clf = (time.perf_counter() - t0) * 1000
        i = int(np.argmax(probs))
        nome, conf = self.clf.nomes[i], float(probs[i])
        self.previsao = (nome, conf)

        self.seg, t_seg = None, None
        if self.destacar.get():
            retangulo = retangulo_central(self.img, frac) if self.usar_centro.get() else None
            t0 = time.perf_counter()
            self.seg = segmentar(self.img, retangulo, METODOS[self.metodo.get()])
            t_seg = (time.perf_counter() - t0) * 1000

        self.resultado.config(text=ROTULOS.get(nome, nome), fg=CORES.get(nome, "#000"))
        self.confianca.config(text=f"Confiança: {conf:.0%}")
        self.aviso.config(text="" if conf >= LIMIAR_CONFIANCA else
                          "Confiança baixa: o modelo não tem certeza. Tente aproximar o objeto "
                          "ou deixá-lo dentro do retângulo.")
        for n, p in zip(self.clf.nomes, probs):
            c, v = self.barras[n]
            c.delete("all")
            c.create_rectangle(0, 0, int(150 * float(p)), 14, fill=CORES.get(n, "#555"), width=0)
            v.config(text=f"{float(p):.0%}")
        self.aviso_seg.config(text="Objeto não localizado; classificação feita na região selecionada."
                              if self.seg is not None and self.seg.contorno is None else "")
        tempos = f"Classificação: {t_clf:.1f} ms"
        if t_seg is not None:
            tempos = f"Segmentação: {t_seg:.1f} ms\n{tempos}"
        self.tempos.config(text=tempos)
        self.mostrar(frac)
        self.mostrar_miniaturas()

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
            cor = hex_para_rgb(CORES.get(nome, "#555555"))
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
            return
        nomes = ["Original", "Filtro bilateral", f"Máscara ({self.metodo.get()} + morfologia)", "Contorno"]
        self.fotos_etapas = []
        for (rotulo_img, rotulo_txt), etapa, nome in zip(self.miniaturas, self.seg.etapas.values(), nomes):
            h, w = etapa.shape[:2]
            mini = cv2.resize(cv2.cvtColor(etapa, cv2.COLOR_BGR2RGB), (MINIATURA, max(1, round(h * MINIATURA / w))),
                              interpolation=cv2.INTER_AREA)
            foto = ImageTk.PhotoImage(Image.fromarray(mini))
            self.fotos_etapas.append(foto)
            rotulo_img.config(image=foto)
            rotulo_txt.config(text=nome)
        self.etapas.grid()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=str(RAIZ / "models" / "binario.onnx"))
    a = p.parse_args()
    if not Path(a.modelo).exists():
        sys.exit(f"modelo não encontrado: {a.modelo}")
    raiz = tk.Tk()
    App(raiz, a.modelo)
    raiz.mainloop()


if __name__ == "__main__":
    main()
