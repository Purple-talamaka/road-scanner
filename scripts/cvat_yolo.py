import zipfile
from dataclasses import dataclass
from pathlib import Path

CANON = ['D00', 'D10', 'D20', 'D40']


@dataclass
class Box:
    cls: str
    cx: float
    cy: float
    w: float
    h: float

    def xyxy(self, W: float, H: float):
        return ((self.cx - self.w / 2) * W, (self.cy - self.h / 2) * H,
                (self.cx + self.w / 2) * W, (self.cy + self.h / 2) * H)


class Export:

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem
        self.frames: dict[str, list[Box]] = {}
        self._load()

    def _files(self):
        out = {}
        if self.path.is_dir():
            for p in self.path.rglob('*'):
                if p.is_file():
                    out[p.relative_to(self.path).as_posix()] = (lambda p=p: p.read_bytes())
        else:
            z = zipfile.ZipFile(self.path)
            for n in z.namelist():
                if not n.endswith('/'):
                    out[n] = (lambda n=n, z=z: z.read(n))
        return out

    def _load(self):
        files = self._files()
        names_key = next((k for k in files if k.endswith('obj.names')), None)
        if names_key is None:
            raise ValueError(f'{self.path}: нет obj.names, это точно выгрузка YOLO 1.1?')
        names = [ln.strip() for ln in files[names_key]().decode('utf-8').splitlines() if ln.strip()]
        for n in names:
            if n not in CANON:
                raise ValueError(f'{self.path}: неизвестный класс {n!r} в obj.names {names}')
        self.names = names
        listed = []
        lst_key = next((k for k in files if k.endswith('train.txt')), None)
        if lst_key:
            listed = [Path(ln.strip()).stem for ln in files[lst_key]().decode('utf-8').splitlines() if ln.strip()]
        txt = {Path(k).stem: k for k in files if '/obj_train_data/' in '/' + k and k.endswith('.txt')}
        for stem in listed or list(txt):
            boxes = []
            if stem in txt:
                for ln in files[txt[stem]]().decode('utf-8').splitlines():
                    p = ln.split()
                    if len(p) == 5:
                        boxes.append(Box(names[int(p[0])], *map(float, p[1:])))
            self.frames[stem] = boxes

    def __repr__(self):
        n = sum(len(v) for v in self.frames.values())
        return f'Export({self.name}: кадров {len(self.frames)}, рамок {n}, классы {self.names})'


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
