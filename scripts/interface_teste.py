"""Interface de teste: escolha uma imagem e veja se o classificador a considera orgânica ou reciclável.

Uso:
    python scripts/interface_teste.py
    python scripts/interface_teste.py --modelo caminho/outro_modelo.onnx

Botões: "Escolher imagem", "<" e ">" percorrem as outras imagens da mesma pasta.
"Usar só o centro" classifica apenas a região dentro do retângulo.
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.classificador import Classificador  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LIMIAR_CONFIANCA = 0.85
VISOR = (640, 480)
CORES = {"organico": "#7a4a1e", "reciclavel": "#0a7f5a"}  # marrom: orgânico (CONAMA 275/2001)
ROTULOS = {"organico": "Orgânico", "reciclavel": "Reciclável"}


def recorte_central(img: np.ndarray, frac: float) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y, x = (h - ch) // 2, (w - cw) // 2
    return img[y:y + ch, x:x + cw]


class App:
    def __init__(self, raiz: tk.Tk, modelo: str):
        self.raiz = raiz
        self.clf = Classificador(modelo)
        self.img: np.ndarray | None = None
        self.arquivos: list[Path] = []
        self.indice = -1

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
                  command=lambda _=None: self.atualizar()).pack(side="left")
        self.frac_txt = ttk.Label(barra, width=5)
        self.frac_txt.pack(side="left")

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

    def atualizar(self) -> None:
        frac = round(self.frac.get(), 2)
        self.frac_txt.config(text=f"{frac:.0%}" if self.usar_centro.get() else "")
        if self.img is None:
            return
        entrada = recorte_central(self.img, frac) if self.usar_centro.get() else self.img
        probs = self.clf.probabilidades(entrada)
        i = int(np.argmax(probs))
        nome, conf = self.clf.nomes[i], float(probs[i])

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
        self.mostrar(frac)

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
        self.foto = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.visor.config(image=self.foto, width=VISOR[0], height=VISOR[1])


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
