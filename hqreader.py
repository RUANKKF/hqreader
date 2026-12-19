"""hqreader - leitor de quadrinhos com auto-zoom em balões de fala (máscara exata)."""
import sys, os, io, json, glob, hashlib, shutil, threading, argparse, zipfile, collections
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np
import cv2
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QPointF, QRectF

REPO, WEIGHTS = "kitsumed/yolov8m_seg-speech-bubble", "model.pt"
CACHE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "hqreader")
ZOOM = 1.6  # quanto o balão cresce em relação ao tamanho que já tem na tela
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
RAR_MSG = ("Para abrir .cbr/.rar é preciso o UnRAR ou 7-Zip.\n"
           "Instale o 7-Zip (https://7-zip.org) ou converta o arquivo para .cbz.")


# ---------------------------------------------------------------- fontes
def nat(s):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_rar_tool():
    import rarfile
    cands = [shutil.which(n) for n in ("unrar", "UnRAR", "7z", "7zz", "bsdtar")]
    for pat in (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe",
                r"C:\Program Files\WinRAR\UnRAR.exe", r"C:\Program Files\WinRAR\Rar.exe",
                r"C:\Program Files\YACReader\**\7z.exe", r"C:\Program Files\YACReader\**\unrar.exe"):
        cands += glob.glob(pat, recursive=True)
    for c in filter(None, cands):
        n = os.path.basename(c).lower()
        if "unrar" in n or n.startswith("rar"):
            rarfile.UNRAR_TOOL = c
        elif n.startswith("7z"):
            rarfile.UNRAR_TOOL = "__none__"
            rarfile.SEVENZIP_TOOL = c
        elif "bsdtar" in n:
            rarfile.BSDTAR_TOOL = c
        else:
            continue
        return c
    return None


class Source:
    def __init__(self, path):
        self.path, self.lock = os.path.abspath(path), threading.Lock()
        low = self.path.lower()
        if os.path.isdir(self.path):
            self.kind = "dir"
            self.names = sorted((os.path.join(r, f) for r, _, fs in os.walk(self.path) for f in fs
                                 if f.lower().endswith(IMG_EXT)), key=nat)
            self.key = hashlib.sha1(self.path.lower().encode()).hexdigest()[:16]
            return
        h = hashlib.sha1(str(os.path.getsize(self.path)).encode())
        with open(self.path, "rb") as f:
            h.update(f.read(1 << 20))
        self.key = h.hexdigest()[:16]
        if low.endswith((".cbr", ".rar")):
            import rarfile
            if not find_rar_tool():
                raise RuntimeError(RAR_MSG)
            try:
                self.arc = rarfile.RarFile(self.path)
            except Exception as e:
                raise RuntimeError(f"{RAR_MSG}\n\n({e})")
            self.kind = "rar"
        elif zipfile.is_zipfile(self.path):
            self.arc, self.kind = zipfile.ZipFile(self.path), "zip"
        else:
            raise RuntimeError("Formato não suportado (use .cbz/.zip/.cbr/.rar ou pasta).")
        self.names = sorted((n for n in self.arc.namelist() if n.lower().endswith(IMG_EXT)
                             and "__macosx" not in n.lower()), key=nat)

    def read(self, i):
        with self.lock:
            if self.kind == "dir":
                with open(self.names[i], "rb") as f:
                    return f.read()
            return self.arc.read(self.names[i])


# ---------------------------------------------------------------- cache
class Cache:
    def __init__(self, key):
        os.makedirs(CACHE, exist_ok=True)
        self.f, self.lock = os.path.join(CACHE, key + ".v2.json"), threading.Lock()
        try:
            with open(self.f, encoding="utf8") as fh:
                self.d = json.load(fh)
        except Exception:
            self.d = {}
        self.d.setdefault("pages", {})

    def save(self):
        with self.lock:
            tmp = self.f + ".tmp"
            with open(tmp, "w", encoding="utf8") as fh:
                json.dump(self.d, fh, separators=(",", ":"))
            os.replace(tmp, self.f)

    def get(self, i):
        return self.d["pages"].get(str(i))

    def put(self, i, polys):
        self.d["pages"][str(i)] = polys
        self.save()

    @property
    def manga(self):
        return bool(self.d.get("manga"))

    @manga.setter
    def manga(self, v):
        self.d["manga"] = bool(v)
        self.save()


# ---------------------------------------------------------------- detecção
_model, _mlock = None, threading.Lock()


def get_model():
    global _model
    with _mlock:
        if _model is None:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO
            _model = YOLO(hf_hub_download(REPO, WEIGHTS))
        return _model


def _bbox(p):
    a = np.asarray(p)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def _same(p, q):
    """True se as caixas se sobrepõem muito (IoU > .5 ou contenção > .8)."""
    a, b = _bbox(p), _bbox(q)
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    i, aa, ab = iw * ih, (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return i / (aa + ab - i) > .5 or i / min(aa, ab) > .8


def is_balloon(bgr, p):
    """Filtra falsos positivos: balão tem interior claro, pouco saturado e com texto escuro."""
    x0, y0, x1, y1 = (int(v) for v in _bbox(p))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return False
    crop = bgr[y0:y1 + 1, x0:x1 + 1]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(p) - (x0, y0)).astype(np.int32)], 255)
    m = cv2.erode(m, np.ones((5, 5), np.uint8))  # ignora o contorno
    if m.sum() == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[m > 0]
    v, s = hsv[:, 2].astype(int), hsv[:, 1].astype(int)
    bright = v > 175
    dark = (v < 100).mean()
    # saturação tolerante: papel antigo/amarelado fica ~80-100; pele/objetos coloridos passam disso
    return bright.mean() > .5 and np.median(s[bright]) < 115 and .01 < dark < .4


def detect(bgr, conf=0.25):
    """Polígonos [[x,y],...] (coords da imagem original). Passa na página inteira e em
    2 metades sobrepostas (o modelo perde balões em páginas grandes); duplicatas são fundidas."""
    h, w = bgr.shape[:2]
    tiles = [(0, 0, w, h)]
    if h >= w * 1.1:
        tiles += [(0, 0, w, int(h * .55)), (0, int(h * .45), w, h)]
    elif w >= h * 1.1:
        tiles += [(0, 0, int(w * .55), h), (int(w * .45), 0, w, h)]
    out = []
    for x0, y0, x1, y1 in tiles:
        r = get_model().predict(bgr[y0:y1, x0:x1], conf=conf, device="cpu", verbose=False, retina_masks=True)[0]
        if r.masks is None:
            continue
        for p in r.masks.xy:
            if len(p) < 3:
                continue
            p = np.round(np.asarray(p) + (x0, y0), 1)
            if not is_balloon(bgr, p):
                continue
            for k, q in enumerate(out):
                if _same(p, q):
                    if cv2.contourArea(p.astype(np.float32)) > cv2.contourArea(np.asarray(q, np.float32)):
                        out[k] = p.tolist()
                    break
            else:
                out.append(p.tolist())
    return out

def reading_order(polys, manga=False):
    """Agrupa em linhas por sobreposição vertical; ordena cada linha em x."""
    if not polys:
        return []
    bb = []
    for k, p in enumerate(polys):
        a = np.asarray(p)
        bb.append((k, a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()))
    rows = []  # cada linha: [top, bottom, [itens]]
    for b in sorted(bb, key=lambda b: b[2]):
        for row in rows:
            ov = min(b[4], row[1]) - max(b[2], row[0])
            if ov > 0.35 * min(b[4] - b[2], row[1] - row[0]):
                row[0], row[1] = min(row[0], b[2]), max(row[1], b[4])
                row[2].append(b)
                break
        else:
            rows.append([b[2], b[4], [b]])
    order = []
    for row in sorted(rows, key=lambda r: r[0]):
        order += [b[0] for b in sorted(row[2], key=lambda b: -b[1] if manga else b[1])]
    return order


class Detector(QtCore.QObject):
    done = QtCore.Signal(int)
    failed = QtCore.Signal(str)

    def __init__(self, src, cache):
        super().__init__()
        self.src, self.cache = src, cache
        self.q, self.cv, self.busy = collections.deque(), threading.Condition(), None
        self.stop = False
        threading.Thread(target=self.run, daemon=True).start()

    def request(self, pages, urgent=False):
        with self.cv:
            for p in pages:
                if 0 <= p < len(self.src.names) and self.cache.get(p) is None and p not in self.q and p != self.busy:
                    self.q.appendleft(p) if urgent else self.q.append(p)
            self.cv.notify()

    def run(self):
        while not self.stop:
            with self.cv:
                while not self.q and not self.stop:
                    self.cv.wait()
                if self.stop:
                    return
                self.busy = p = self.q.popleft()
            try:
                if self.cache.get(p) is None:
                    img = cv2.imdecode(np.frombuffer(self.src.read(p), np.uint8), cv2.IMREAD_COLOR)
                    self.cache.put(p, detect(img) if img is not None else [])
                self.done.emit(p)
            except Exception as e:
                self.failed.emit(f"Falha na detecção: {e}")
            self.busy = None


# ---------------------------------------------------------------- viewer
def cutout(img, poly, pad=6):
    """QImage do balão recortado com a máscara exata (alpha suavizado) + origem."""
    a = np.asarray(poly, np.float32)
    x0, y0 = max(int(a[:, 0].min()) - pad, 0), max(int(a[:, 1].min()) - pad, 0)
    x1, y1 = min(int(a[:, 0].max()) + pad + 1, img.width()), min(int(a[:, 1].max()) + pad + 1, img.height())
    crop = img.copy(x0, y0, x1 - x0, y1 - y0).convertToFormat(QtGui.QImage.Format_RGB32)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((a - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0)  # borda suave
    buf = np.ascontiguousarray(np.frombuffer(crop.constBits(), np.uint8).reshape(crop.height(), crop.bytesPerLine())[:, :crop.width() * 4].reshape(crop.height(), crop.width(), 4)).copy()
    buf[:, :, 3] = m
    out = QtGui.QImage(buf.data, buf.shape[1], buf.shape[0], buf.shape[1] * 4, QtGui.QImage.Format_ARGB32).copy()
    return out, (x0, y0)


def ease(t):
    return 1 - (1 - t) ** 3


class Viewer(QtWidgets.QWidget):
    def __init__(self, manga=None):
        super().__init__()
        self.setWindowTitle("hqreader")
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet("background:#111")
        self.resize(1100, 800)
        self.src = self.cache = self.det = None
        self.page, self.img, self.polys, self.order = 0, None, [], []
        self.bi, self.balloon_mode, self.manga_cli = -1, True, manga
        self.pending, self.msg, self.t = None, "Ctrl+O ou arraste um .cbz/.cbr/pasta", 1.0
        self.cut = None
        self.anim = QtCore.QVariantAnimation(self, duration=250, startValue=0.0, endValue=1.0)
        self.anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._tick)
        self.msg_timer = QtCore.QTimer(self, singleShot=True, interval=2500, timeout=self._clear_msg)

    # ---- abrir
    def open(self, path):
        try:
            src = Source(path)
            if not src.names:
                raise RuntimeError("Nenhuma imagem encontrada.")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "hqreader", str(e))
            return
        if self.det:
            self.det.stop = True
            with self.det.cv:
                self.det.cv.notify()
        self.src, self.cache = src, Cache(src.key)
        if self.manga_cli:
            self.cache.manga = True
        self.det = Detector(src, self.cache)
        self.det.done.connect(self._detected)
        self.det.failed.connect(lambda m: self.toast(m, 6000))
        self.setWindowTitle(f"hqreader - {os.path.basename(src.path)}")
        self.goto(0, -1)

    def toast(self, m, ms=2500):
        self.msg = m
        self.msg_timer.start(ms)
        self.update()

    def _clear_msg(self):
        self.msg = ""
        self.update()

    # ---- páginas
    def goto(self, p, bi=-1):
        if not self.src:
            return
        p = max(0, min(p, len(self.src.names) - 1))
        self.page, self.bi, self.t, self.cut = p, -1, 1.0, None
        self.anim.stop()
        self.img = QtGui.QImage.fromData(self.src.read(p))
        self.polys, self.order, self.pending = [], [], bi
        self.det.request([p], urgent=True)
        self.det.request(range(p + 1, p + 4))
        self._load_polys()
        self.update()

    def _load_polys(self):
        d = self.cache.get(self.page)
        if d is None:
            return False
        self.polys = d
        self.order = reading_order(d, self.cache.manga)
        if self.pending is not None:
            bi, self.pending = self.pending, None
            if self.balloon_mode and self.order and bi != -1:
                self.show_balloon(len(self.order) - 1 if bi == "last" else bi)
        return True

    def _detected(self, p):
        if p == self.page and not self.polys:
            self._load_polys()
            self.update()

    # ---- balão
    def show_balloon(self, k):
        self.bi = k
        self.cut = cutout(self.img, self.polys[self.order[k]])
        self.anim.stop()
        self.anim.start()
        self.update()

    def _tick(self, v):
        self.t = v
        self.update()

    def next(self):
        if not self.src:
            return
        if self.balloon_mode and self.order and self.bi + 1 < len(self.order):
            self.show_balloon(self.bi + 1)
        elif self.page + 1 < len(self.src.names):
            self.goto(self.page + 1)
        else:
            self.toast("Fim.")

    def prev(self):
        if not self.src:
            return
        if self.balloon_mode and self.bi > 0:
            self.show_balloon(self.bi - 1)
        elif self.bi == 0:
            self.bi, self.t, self.cut = -1, 1.0, None
            self.update()
        elif self.page > 0:
            self.goto(self.page - 1, "last")
        else:
            self.toast("Início.")

    # ---- geometria
    def page_rect(self):
        w, h = self.width(), self.height()
        s = min(w / self.img.width(), h / self.img.height())
        pw, ph = self.img.width() * s, self.img.height() * s
        return QRectF((w - pw) / 2, (h - ph) / 2, pw, ph), s

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor("#111"))
        if self.img is None or self.img.isNull():
            p.setPen(QtGui.QColor("#aaa"))
            p.drawText(self.rect(), Qt.AlignCenter, self.msg)
            return
        pr, s = self.page_rect()
        p.drawImage(pr, self.img)
        if self.bi >= 0 and self.cut:
            self._paint_balloon(p, pr, s)
        elif self.cache.get(self.page) is None:
            self._hud(p, "Detectando balões...", 0)
        info = f"{self.page + 1}/{len(self.src.names)}"
        if self.balloon_mode and self.order:
            info += f"  balão {max(self.bi + 1, 0)}/{len(self.order)}"
        info += "  MANGÁ ←" if self.cache.manga else "  Ocidental →"
        self._hud(p, info, 1)
        if self.msg:
            self._hud(p, self.msg, 2)

    def _paint_balloon(self, p, pr, s):
        e = ease(self.t) if self.anim.state() == QtCore.QAbstractAnimation.Running else 1.0
        q, (ox, oy) = self.cut
        poly = self.polys[self.order[self.bi]]
        p.fillRect(self.rect(), QtGui.QColor(0, 0, 0, int(150 * e)))
        # zoom leve (ZOOM x o tamanho na tela), no próprio lugar do balão, sem sair da janela
        src = QRectF(pr.x() + ox * s, pr.y() + oy * s, q.width() * s, q.height() * s)
        W, H = self.width(), self.height()
        k = min(s * ZOOM, W * .9 / q.width(), H * .9 / q.height())
        dst = QRectF(0, 0, q.width() * k, q.height() * k)
        c = src.center()
        dst.moveCenter(QPointF(min(max(c.x(), dst.width() / 2), W - dst.width() / 2),
                               min(max(c.y(), dst.height() / 2), H - dst.height() / 2)))
        cur = QRectF(*(a + (b - a) * e for a, b in zip((src.x(), src.y(), src.width(), src.height()),
                                                       (dst.x(), dst.y(), dst.width(), dst.height()))))
        sc = cur.width() / q.width()
        path = QtGui.QPainterPath()
        path.addPolygon(QtGui.QPolygonF([QPointF(cur.x() + (x - ox) * sc, cur.y() + (y - oy) * sc) for x, y in poly]))
        path.closeSubpath()
        for i, a in enumerate((12, 18, 26)):  # sombra suave
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, a), (3 - i) * 5 * sc ** .3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path.translated(3 * sc ** .3, 5 * sc ** .3))
        p.drawImage(cur, q)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 150), 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def _hud(self, p, text, slot):
        f = p.font()
        f.setPointSize(10)
        p.setFont(f)
        r = p.fontMetrics().boundingRect(text).adjusted(-8, -4, 8, 4)
        if slot == 0:
            r.moveCenter(self.rect().center())
        elif slot == 1:
            r.moveTo(10, self.height() - r.height() - 10)
        else:
            r.moveTo((self.width() - r.width()) // 2, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 170))
        p.drawRoundedRect(r, 6, 6)
        p.setPen(QtGui.QColor("#eee"))
        p.drawText(r, Qt.AlignCenter, text)

    # ---- input
    def keyPressEvent(self, e):
        k, m = e.key(), e.modifiers()
        if k in (Qt.Key_Space, Qt.Key_Right):
            self.next()
        elif k in (Qt.Key_Left, Qt.Key_Backspace):
            self.prev()
        elif k == Qt.Key_PageDown:
            self.goto(self.page + 1)
        elif k == Qt.Key_PageUp:
            self.goto(self.page - 1)
        elif k == Qt.Key_Escape:
            if self.bi >= 0:
                self.bi, self.t, self.cut = -1, 1.0, None
                self.update()
            elif self.isFullScreen():
                self.showNormal()
        elif k == Qt.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif k == Qt.Key_Z:
            self.balloon_mode = not self.balloon_mode
            if not self.balloon_mode:
                self.bi, self.t, self.cut = -1, 1.0, None
            self.toast("Modo balão: " + ("ligado" if self.balloon_mode else "desligado"))
        elif k == Qt.Key_M and self.cache:
            self.cache.manga = not self.cache.manga
            self.order = reading_order(self.polys, self.cache.manga)
            self.bi, self.t, self.cut = -1, 1.0, None
            self.toast("Modo mangá (direita→esquerda)" if self.cache.manga else "Modo ocidental (esquerda→direita)")
        elif k == Qt.Key_O and m & Qt.ControlModifier:
            if m & Qt.ShiftModifier:
                d = QtWidgets.QFileDialog.getExistingDirectory(self, "Abrir pasta")
            else:
                d, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir quadrinho", "",
                                                             "Quadrinhos (*.cbz *.zip *.cbr *.rar);;Todos (*)")
            if d:
                self.open(d)
        else:
            return super().keyPressEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.next()
        elif e.button() == Qt.RightButton:
            self.prev()

    def wheelEvent(self, e):
        self.prev() if e.angleDelta().y() > 0 else self.next()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        u = e.mimeData().urls()
        if u:
            self.open(u[0].toLocalFile())


def main():
    ap = argparse.ArgumentParser(description="hqreader")
    ap.add_argument("file", nargs="?")
    ap.add_argument("--manga", action="store_true", help="ordem de leitura direita->esquerda")
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    v = Viewer(manga=a.manga or None)
    v.show()
    if a.file:
        QtCore.QTimer.singleShot(0, lambda: v.open(a.file))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
