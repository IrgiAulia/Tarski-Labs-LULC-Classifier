"""Tarski Labs - LULC Classifier processing core.

Pure GDAL + NumPy (+ scikit-learn for ML models). No QGIS imports, so every
function here is safe to run inside a QgsTask worker thread.

Algorithms re-implemented from:
  * SAGA imagery_classification (Grid_Classify_Supervised): minimum distance,
    Mahalanobis distance, maximum likelihood, spectral angle mapping,
    parallelepiped; imagery_isocluster (ISODATA); grid_filter (Majority).
  * Semi-Automatic Classification Plugin: random forest, SVM, multi-layer
    perceptron, accuracy assessment, classification report, sieve.

Performance notes (tuned on Apple Silicon, valid everywhere):
  * Blocks are sized by memory (not a fixed row count) and aligned to the
    source tile height, so wide scenes no longer create huge blocks.
  * The next block is read on a helper thread (with multi-threaded GDAL
    decoding) while the current one is classified, and prediction is split
    across cores. One core is always left free for the QGIS interface.
  * Outputs are written with multi-threaded DEFLATE + predictor.
"""
import math
import os
import pickle
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from xml.sax.saxutils import quoteattr

import numpy as np
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

BLOCK_ROWS = 256              # kept for backwards compatibility
BLOCK_FLOATS = 1 << 22        # ~16 MB of float32 input per block
MAX_SAMPLES_PER_CLASS = 20000
SVM_SAMPLES_PER_CLASS = 2000  # SVC fit ~n^2, predict ~n: more rarely helps
MIN_CHUNK = 32768             # rows per parallel prediction chunk
GDAL_311 = int(gdal.VersionInfo()) >= 3110000
GDAL_38 = int(gdal.VersionInfo()) >= 3080000

SUPERVISED = {
    'mindist': 'Minimum Distance',
    'mahalanobis': 'Mahalanobis Distance',
    'maxlike': 'Maximum Likelihood',
    'sam': 'Spectral Angle Mapper',
    'parallelepiped': 'Parallelepiped',
    'rf': 'Random Forest',
    'svm': 'Support Vector Machine',
    'mlp': 'Multi-layer Perceptron',
}
UNSUPERVISED = {
    'kmeans': 'K-Means',
    'isodata': 'ISODATA',
}
STATISTICAL = ('mindist', 'mahalanobis', 'maxlike', 'sam', 'parallelepiped')
THRESHOLD_METHODS = ('mindist', 'mahalanobis', 'maxlike', 'sam')

PALETTE = [
    '#1a9850', '#d73027', '#4575b4', '#fee08b', '#8c510a', '#66bd63',
    '#f46d43', '#74add1', '#bababa', '#762a83', '#a6d96a', '#fdae61',
    '#313695', '#e7298a', '#35978f', '#bf812d',
]

GTIFF_OPTS = ['COMPRESS=DEFLATE', 'TILED=YES', 'BIGTIFF=IF_SAFER',
              'NUM_THREADS=ALL_CPUS']


class Cancelled(Exception):
    pass


def _noop(*_):
    return False


def n_threads():
    """Worker threads: every core but one, so QGIS stays responsive."""
    return max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------- input

def build_stack(paths, out_vrt):
    """Stack rasters into one virtual multiband raster (no pixel copy).

    Every band of every input is used. GDAL < 3.8 only takes the first band
    of each file in separate mode, so multiband inputs are split first.
    """
    paths = list(paths)
    if len(paths) == 1:
        return paths[0]
    counts = [gdal.Open(p).RasterCount for p in paths]
    srcs = paths
    if not GDAL_38 and max(counts) > 1:
        base = os.path.splitext(out_vrt)[0]
        srcs = []
        for i, (p, n) in enumerate(zip(paths, counts)):
            for b in range(1, n + 1):
                single = '%s_s%d_b%d.vrt' % (base, i, b)
                gdal.BuildVRT(single, [p], bandList=[b])
                srcs.append(single)
    vrt = gdal.BuildVRT(out_vrt, srcs, separate=True, resolution='highest')
    if vrt is None or vrt.RasterCount != sum(counts):
        raise ValueError('Could not stack the selected rasters (check that '
                         'they share one CRS).')
    vrt = None
    return out_vrt


def stack_info(path):
    ds = gdal.Open(path)
    gt = ds.GetGeoTransform()
    return {
        'bands': ds.RasterCount, 'width': ds.RasterXSize,
        'height': ds.RasterYSize, 'res': (abs(gt[1]), abs(gt[5])),
        'wkt': ds.GetProjection(), 'geotransform': gt,
    }


def _nodata(ds):
    return [ds.GetRasterBand(i + 1).GetNoDataValue()
            for i in range(ds.RasterCount)]


_INT_TYPES = {getattr(gdal, n) for n in (
    'GDT_Byte', 'GDT_Int8', 'GDT_UInt16', 'GDT_Int16', 'GDT_UInt32',
    'GDT_Int32', 'GDT_UInt64', 'GDT_Int64') if hasattr(gdal, n)}


def _is_int(ds):
    return all(ds.GetRasterBand(i + 1).DataType in _INT_TYPES
               for i in range(ds.RasterCount))


def _to_pixels(a, nodata, integer=False, mask_nodata=True):
    """(bands, rows, cols) array -> C-ordered (pixels, bands) float32 + mask."""
    if a.ndim == 2:
        a = a[None]
    a = a.reshape(a.shape[0], -1)
    X = np.ascontiguousarray(a.T, dtype=np.float32)
    if integer:
        valid = np.ones(len(X), bool)
    else:
        valid = np.isfinite(X).all(1)
    if mask_nodata:
        for i, nd in enumerate(nodata):
            if nd is not None and not math.isnan(nd):
                valid &= a[i] != nd
    return X, valid


def _read(ds, xoff, yoff, w, h, nodata=None, mask_nodata=True):
    """Read a window as (pixels, bands) float32 plus a valid-pixel mask."""
    if nodata is None:
        nodata = _nodata(ds)
    return _to_pixels(ds.ReadAsArray(xoff, yoff, w, h), nodata,
                      mask_nodata=mask_nodata)


class _Reader:
    """Thread-friendly block reader.

    A path is opened once per thread (GDAL handles are not thread safe) with
    multi-threaded decoding; an in-memory dataset (preview) is read once.
    """

    def __init__(self, src):
        self._local = threading.local()
        if isinstance(src, str):
            self.path = src
            ds = gdal.Open(src)
            self.arr = None
        else:
            self.path = None
            ds = src
            self.arr = ds.ReadAsArray()
            if self.arr.ndim == 2:
                self.arr = self.arr[None]
        self.nx, self.ny, self.bands = ds.RasterXSize, ds.RasterYSize, ds.RasterCount
        self.nodata = _nodata(ds)
        self.integer = _is_int(ds)
        self.block_y = ds.GetRasterBand(1).GetBlockSize()[1]
        self.gt, self.wkt = ds.GetGeoTransform(), ds.GetProjection()

    def _ds(self):
        ds = getattr(self._local, 'ds', None)
        if ds is None:
            gdal.SetThreadLocalConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')
            ds = self._local.ds = gdal.Open(self.path)
        return ds

    def raw(self, r0, h):
        if self.arr is not None:
            return self.arr[:, r0:r0 + h, :]
        return self._ds().ReadAsArray(0, r0, self.nx, h)

    def read(self, r0, h):
        return _to_pixels(self.raw(r0, h), self.nodata, self.integer)


def _block_rows(nx, bands, block_y=1, floats=BLOCK_FLOATS):
    """Rows per block from a memory budget, aligned to the tile height."""
    rows = max(1, int(floats / max(1, nx * bands)))
    if 1 < block_y <= 1024 and rows >= block_y:
        rows -= rows % block_y
    return rows


def _prefetch(fn, items):
    """Yield fn(item) in order, computing the next one on a helper thread."""
    items = list(items)
    if not items:
        return
    ex = ThreadPoolExecutor(1, thread_name_prefix='tarski-io')
    try:
        fut = ex.submit(fn, items[0])
        for i in range(len(items)):
            res = fut.result()
            if i + 1 < len(items):
                fut = ex.submit(fn, items[i + 1])
            yield res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ------------------------------------------------------------------ training

def _ogr_mem():
    drv = gdal.GetDriverByName('MEM') if GDAL_311 else ogr.GetDriverByName('Memory')
    return drv.Create('', 0, 0, 0, gdal.GDT_Unknown) if GDAL_311 \
        else drv.CreateDataSource('')


def extract_samples(path, rois, max_per_class=MAX_SAMPLES_PER_CLASS,
                    seed=0, cancel=_noop, return_groups=False,
                    mask_nodata=True):
    """Pixel values under ROI geometries.

    rois: iterable of (class_id, wkb) with geometries already in the raster
    CRS. Each geometry is rasterised in its own small window, so memory stays
    proportional to ROI size, not image size. Points are sampled directly.
    Returns X (n, bands) float32 and y (n,) int32 (and the ROI index of each
    pixel when return_groups is True, for ROI-wise validation).
    """
    ds = gdal.Open(path) if isinstance(path, str) else path
    gt = ds.GetGeoTransform()
    inv = gdal.InvGeoTransform(gt)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    nodata = _nodata(ds)
    srs = osr.SpatialReference()
    if ds.GetProjection():
        srs.ImportFromWkt(ds.GetProjection())
    vds = _ogr_mem()
    lyr = vds.CreateLayer('roi', srs)
    mem_drv = gdal.GetDriverByName('MEM')
    xs, ys, gs = [], [], []
    for gi, (cid, wkb) in enumerate(rois):
        if cancel():
            raise Cancelled()
        geom = ogr.CreateGeometryFromWkb(bytes(wkb))
        if geom is None or geom.IsEmpty():
            continue
        gtype = ogr.GT_Flatten(geom.GetGeometryType())
        if gtype in (ogr.wkbPoint, ogr.wkbMultiPoint):
            pts = [geom] if gtype == ogr.wkbPoint else \
                [geom.GetGeometryRef(i) for i in range(geom.GetGeometryCount())]
            for pt in pts:
                c, r = gdal.ApplyGeoTransform(inv, pt.GetX(), pt.GetY())
                c, r = int(math.floor(c)), int(math.floor(r))
                if 0 <= c < nx and 0 <= r < ny:
                    a, valid = _read(ds, c, r, 1, 1, nodata, mask_nodata)
                    if valid[0]:
                        xs.append(a)
                        ys.append(np.full(1, int(cid), np.int32))
                        gs.append(np.full(1, gi, np.int32))
            continue
        minx, maxx, miny, maxy = geom.GetEnvelope()
        cols, rows = zip(*[gdal.ApplyGeoTransform(inv, x, y)
                           for x in (minx, maxx) for y in (miny, maxy)])
        c0, r0 = max(int(math.floor(min(cols))), 0), max(int(math.floor(min(rows))), 0)
        c1, r1 = min(int(math.ceil(max(cols))), nx), min(int(math.ceil(max(rows))), ny)
        if c0 >= nx or r0 >= ny or c1 <= 0 or r1 <= 0:
            continue
        c1, r1 = max(c1, c0 + 1), max(r1, r0 + 1)
        w, h = c1 - c0, r1 - r0
        mem = mem_drv.Create('', w, h, 1, gdal.GDT_Byte)
        ox, oy = gdal.ApplyGeoTransform(gt, c0, r0)
        mem.SetGeoTransform((ox, gt[1], gt[2], oy, gt[4], gt[5]))
        feat = ogr.Feature(lyr.GetLayerDefn())
        feat.SetGeometry(geom)
        lyr.CreateFeature(feat)
        gdal.RasterizeLayer(mem, [1], lyr, burn_values=[1])
        m = mem.ReadAsArray().astype(bool).ravel()
        if not m.any():  # tiny polygons / lines
            gdal.RasterizeLayer(mem, [1], lyr, burn_values=[1],
                                options=['ALL_TOUCHED=TRUE'])
            m = mem.ReadAsArray().astype(bool).ravel()
        lyr.DeleteFeature(feat.GetFID())
        mem = None
        if not m.any():
            continue
        a, valid = _read(ds, c0, r0, w, h, nodata, mask_nodata)
        a = a[m & valid]
        if len(a):
            xs.append(a)
            ys.append(np.full(len(a), int(cid), np.int32))
            gs.append(np.full(len(a), gi, np.int32))
    if not xs:
        raise ValueError('No training pixels found: check that ROIs overlap '
                         'the selected bands.')
    X, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) > max_per_class:
            idx = np.sort(rng.choice(idx, max_per_class, replace=False))
        keep.append(idx)
    keep = np.concatenate(keep)
    if return_groups:
        return X[keep], y[keep], g[keep]
    return X[keep], y[keep]


def class_signatures(X, y):
    """Per-class spectral statistics (SCP-style spectral signatures)."""
    out = {}
    for c in np.unique(y):
        v = X[y == c]
        out[int(c)] = {'n': len(v), 'mean': v.mean(0), 'std': v.std(0),
                       'min': v.min(0), 'max': v.max(0)}
    return out


def _subsample(X, y, per_class, seed=0):
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) > per_class:
            idx = rng.choice(idx, per_class, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def _threading_backend():
    # Threads only: process-based joblib backends would relaunch the QGIS
    # executable on macOS.
    try:
        from joblib import parallel_config
        return parallel_config(backend='threading', n_jobs=n_threads())
    except ImportError:  # joblib < 1.3
        from joblib import parallel_backend
        return parallel_backend('threading', n_jobs=n_threads())


def _need_sklearn(what):
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise ValueError('%s needs scikit-learn, which is missing from this '
                         'QGIS install. Use a statistical method instead.' % what)


# -------------------------------------------------------------------- models

class Model:
    """One interface for statistical, machine-learning and cluster models."""

    def __init__(self, method, **params):
        self.method = method
        self.params = params
        self.classes = None
        self.names = {}
        self.colors = {}
        self.bands = None

    # -- fitting
    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float32)
        self.bands = X.shape[1]
        self.classes = np.unique(y).astype(np.int32)
        m = self.method
        if m in STATISTICAL:
            self._fit_stats(X, y)
            return self
        if m not in ('rf', 'svm', 'mlp'):
            raise ValueError('Unknown method %s' % m)
        _need_sklearn(SUPERVISED[m])
        if len(self.classes) < 2:
            raise ValueError('%s needs at least two classes.' % SUPERVISED[m])
        self.scaler = None
        if m == 'rf':  # trees are scale-invariant: no scaling needed
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(
                n_estimators=int(self.params.get('trees', 100)),
                # half-size bootstrap + leaves of >= 2 px: ~2x smaller trees,
                # faster training/prediction, same accuracy on noisy pixels
                max_samples=0.5 if len(X) >= 1000 else None,
                min_samples_leaf=2, n_jobs=n_threads(),
                class_weight='balanced', random_state=0)
            Xs = X
        else:
            from sklearn.preprocessing import StandardScaler
            if m == 'svm':
                X, y = _subsample(X, y, SVM_SAMPLES_PER_CLASS)
            self.scaler = StandardScaler().fit(X)
            Xs = self.scaler.transform(X).astype(np.float32)
            if m == 'svm':
                from sklearn.svm import SVC
                clf = SVC(C=float(self.params.get('C', 10.0)), gamma='scale',
                          kernel='rbf', class_weight='balanced',
                          cache_size=512)
            else:
                from sklearn.neural_network import MLPClassifier
                hidden = tuple(int(v) for v in str(
                    self.params.get('hidden', '100')).replace(' ', '').split(',')
                    if v.strip().isdigit() and int(v) > 0)
                # early stopping holds out 10 % per class: needs enough pixels
                early = bool(np.unique(y, return_counts=True)[1].min() >= 10)
                clf = MLPClassifier(hidden_layer_sizes=hidden or (100,),
                                    max_iter=int(self.params.get('max_iter', 300)),
                                    early_stopping=early, random_state=0)
        with _threading_backend():
            clf.fit(Xs, y)
        self.clf = clf
        return self

    def _fit_stats(self, X, y):
        b = X.shape[1]
        self.mu = np.stack([X[y == c].mean(0) for c in self.classes])
        self.sd = np.stack([X[y == c].std(0) for c in self.classes])
        if self.method in ('mahalanobis', 'maxlike'):
            inv, logdet = [], []
            for c in self.classes:
                v = X[y == c].astype(np.float64)
                n = len(v)
                cov = np.cov(v, rowvar=False).reshape(b, b) if n > 1 \
                    else np.eye(b)
                # shrink towards the diagonal when a class has few pixels
                a = b / float(n + b)
                cov = (1 - a) * cov + a * np.diag(np.diag(cov))
                cov += np.eye(b) * (1e-6 * max(np.trace(cov) / b, 1e-6))
                inv.append(np.linalg.inv(cov))
                logdet.append(np.linalg.slogdet(cov)[1])
            self.icov = np.stack(inv)
            self.logdet = np.array(logdet)

    @classmethod
    def from_centroids(cls, centroids, method):
        m = cls('mindist', source=method)
        m.mu = np.asarray(centroids, np.float32)
        m.classes = np.arange(1, len(m.mu) + 1, dtype=np.int32)
        m.bands = m.mu.shape[1]
        return m

    # -- prediction
    def _whiteners(self):
        """Cholesky factors W with icov = W W^T, so maha = |(x-mu) W|^2.

        Computed lazily so models saved by older versions keep working.
        """
        W = self.__dict__.get('_W')
        if W is None:
            W = self._W = np.stack([np.linalg.cholesky(ic) for ic in self.icov]
                                   ).astype(np.float32)
        return W

    def predict(self, X):
        """Return (labels int32, confidence float32 in 0..1). 0 = unclassified."""
        m = self.method
        thr = self.params.get('threshold')
        X = X.astype(np.float32, copy=False)
        if m in ('mindist', 'mahalanobis', 'maxlike', 'parallelepiped'):
            # centre on the class means: avoids float32 cancellation on
            # large digital numbers (e.g. 16-bit reflectance)
            c = self.mu.mean(0).astype(np.float32)
            X = X - c
            mu = (self.mu - c).astype(np.float32)
        if m == 'mindist':
            d = (X * X).sum(1)[:, None] - 2 * (X @ mu.T) + (mu * mu).sum(1)
            d = np.sqrt(np.maximum(d, 0, out=d), out=d)
            return self._from_score(-d, thr and (d.min(1) > thr), dist=d)
        if m in ('mahalanobis', 'maxlike'):
            W = self._whiteners()
            maha = np.empty((len(X), len(self.classes)), np.float32)
            for k in range(len(self.classes)):
                Z = (X - mu[k]) @ W[k]
                maha[:, k] = np.einsum('ij,ij->i', Z, Z)
            if m == 'mahalanobis':
                d = np.sqrt(np.maximum(maha, 0))
                return self._from_score(-d, thr and (d.min(1) > thr), dist=d)
            g = -0.5 * (maha + self.logdet.astype(np.float32))
            g -= g.max(1, keepdims=True)
            p = np.exp(g, out=g)
            p /= p.sum(1, keepdims=True)
            return self._from_proba(p, thr)
        if m == 'sam':
            nx = np.linalg.norm(X, axis=1)[:, None] + 1e-12
            nm = np.linalg.norm(self.mu, axis=1) + 1e-12
            cos = (X @ self.mu.T.astype(np.float32)) / nx / nm
            ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
            return self._from_score(-ang, thr and (ang.min(1) > thr), dist=ang)
        if m == 'parallelepiped':
            k = float(self.params.get('sigma', 2.0))
            lo, hi = mu - k * self.sd, mu + k * self.sd
            d = np.full((len(X), len(self.classes)), np.inf, np.float32)
            for i in range(len(self.classes)):
                inside = ((X >= lo[i]) & (X <= hi[i])).all(1)
                d[inside, i] = np.sqrt(((X[inside] - mu[i]) ** 2).sum(1))
            outside = np.isinf(d).all(1)
            lab, conf = self._from_score(-d, None, dist=np.where(np.isinf(d), 1e30, d))
            lab[outside] = 0
            conf[outside] = 0
            return lab, conf
        sc = self.__dict__.get('scaler')
        Xs = sc.transform(X).astype(np.float32) if sc is not None else X
        if m in ('rf', 'mlp'):
            return self._from_proba(self.clf.predict_proba(Xs), thr)
        s = self.clf.decision_function(Xs)
        if s.ndim == 1:
            s = np.stack([-s, s], 1)
        return self._from_score(s, None)

    def predict_parallel(self, X, pool=None):
        """predict() split into row chunks across a thread pool.

        NumPy, BLAS and libsvm release the GIL, so chunks run truly in
        parallel. Random forest already parallelises over trees.
        """
        n = len(X)
        workers = getattr(pool, '_max_workers', 1) if pool else 1
        if pool is None or self.method == 'rf' or n < 2 * MIN_CHUNK:
            return self.predict(X)
        parts = min(workers, max(1, n // MIN_CHUNK))
        bounds = np.linspace(0, n, parts + 1).astype(int)
        res = list(pool.map(lambda ab: self.predict(X[ab[0]:ab[1]]),
                            zip(bounds[:-1], bounds[1:])))
        return (np.concatenate([r[0] for r in res]),
                np.concatenate([r[1] for r in res]))

    def _from_score(self, score, reject, dist=None):
        idx = score.argmax(1)
        lab = self.classes[idx].astype(np.int32)
        if dist is not None:
            w = 1.0 / (dist + 1e-6)
            conf = w.max(1) / w.sum(1)
        else:
            e = np.exp(score - score.max(1, keepdims=True))
            conf = e.max(1) / e.sum(1)
        if isinstance(reject, np.ndarray):
            lab[reject] = 0
        return lab, conf.astype(np.float32)

    def _from_proba(self, p, thr):
        lab = self.classes[p.argmax(1)].astype(np.int32)
        conf = p.max(1).astype(np.float32)
        if thr:
            lab[conf < thr] = 0
        return lab, conf

    # -- persistence
    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop('_W', None)  # cache, rebuilt on demand
        return d

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f, protocol=4)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        if not isinstance(model, Model):
            raise ValueError('Not a Tarski LULC model file.')
        return model


def holdout_score(method, X, y, params, test=0.3, seed=0, groups=None):
    """Stratified hold-out accuracy.

    With `groups` (the ROI of each pixel), whole ROIs are held out for every
    class that has at least two ROIs. Pixels of one polygon are strongly
    correlated, so a plain pixel split is optimistic; ROI-wise splitting
    gives a more honest estimate. Classes with a single ROI fall back to a
    pixel split.
    """
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        g = None if groups is None else np.unique(groups[idx])
        if g is not None and len(g) >= 2:
            g = rng.permutation(g)
            held = g[:max(1, int(round(len(g) * test)))]
            mask = np.isin(groups[idx], held)
            te.append(idx[mask])
            tr.append(idx[~mask])
        else:
            idx = rng.permutation(idx)
            n = max(1, int(len(idx) * test)) if len(idx) > 1 else 0
            te.append(idx[:n])
            tr.append(idx[n:])
    tr, te = np.concatenate(tr), np.concatenate(te)
    if len(te) == 0 or len(np.unique(y[tr])) < len(np.unique(y)):
        return None
    pred, _ = Model(method, **params).fit(X[tr], y[tr]).predict(X[te])
    return accuracy_from_pairs(y[te], pred)


# --------------------------------------------------------------- clustering

def sample_pixels(path, n=200000, seed=0):
    """Random valid pixels read from a decimated overview of the stack."""
    ds = gdal.Open(path)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    f = max(1.0, math.sqrt(nx * ny / (n * 4.0)))
    w, h = max(1, int(nx / f)), max(1, int(ny / f))
    a = ds.ReadAsArray(0, 0, nx, ny, buf_xsize=w, buf_ysize=h)
    X, valid = _to_pixels(a, _nodata(ds), _is_int(ds))
    X = X[valid]
    if len(X) > n:
        X = X[np.random.default_rng(seed).choice(len(X), n, replace=False)]
    if not len(X):
        raise ValueError('The selected bands contain no valid pixels.')
    return X


def _assign(X, C):
    """Nearest centre (squared distance without the constant |x|^2 term)."""
    return ((C * C).sum(1) - 2.0 * (X @ C.T)).argmin(1)


def _means(X, lab, k):
    counts = np.bincount(lab, minlength=k)
    sums = np.stack([np.bincount(lab, weights=X[:, j], minlength=k)
                     for j in range(X.shape[1])], 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return sums / counts[:, None], counts


def _kmeans_np(X, k, max_iter=100, seed=0):
    """Plain Lloyd k-means with k-means++ seeding (fallback w/o sklearn)."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float64)
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0
                 else X[rng.integers(len(X))])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(int(max_iter)):
        lab = _assign(X, C)
        newC, counts = _means(X, lab, k)
        newC[counts == 0] = C[counts == 0]
        if np.allclose(newC, C):
            break
        C = newC
    return C


def kmeans(X, k, max_iter=100, seed=0):
    X = np.ascontiguousarray(X, dtype=np.float32)
    k = int(min(k, len(X)))
    off = X.mean(0)
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError:
        return _order_by_brightness(_kmeans_np(X - off, k, max_iter, seed) + off)
    # mini-batch: ~2x faster than full k-means for a ~1 % higher inertia
    km = MiniBatchKMeans(n_clusters=k, n_init=3, max_iter=int(max_iter),
                         batch_size=4096, random_state=seed).fit(X - off)
    return _order_by_brightness(km.cluster_centers_ + off)


def isodata(X, k_init=8, k_max=16, max_iter=20, min_samples=None,
            split_std=None, merge_dist=None, seed=0):
    """Compact ISODATA (Ball & Hall 1965), as in SAGA imagery_isocluster."""
    rng = np.random.default_rng(seed)
    off = X.mean(0)
    X = (X - off).astype(np.float64)  # centred: numerically stable
    n, b = X.shape
    min_samples = min_samples or max(20, n // (k_max * 20))
    scale = X.std(0).mean() + 1e-9
    split_std = split_std or 0.6 * scale
    merge_dist = merge_dist or 0.4 * scale
    C = X[rng.choice(n, min(int(k_init), n), replace=False)]
    for it in range(int(max_iter)):
        lab = _assign(X, C)
        C, counts = _means(X, lab, len(C))
        keep = counts >= min_samples
        if keep.sum() == 0:
            keep[counts.argmax()] = True
        C = C[keep]
        lab = _assign(X, C)
        if it % 2 == 0 and len(C) < k_max:  # split
            new, splits = [], 0
            for i, c in enumerate(C):
                v = X[lab == i]
                s = v.std(0) if len(v) else np.zeros(b)
                j = s.argmax()
                if s[j] > split_std and len(v) > 2 * min_samples and \
                        len(C) + splits < k_max:
                    e = np.zeros(b)
                    e[j] = s[j] * 0.5
                    new += [c + e, c - e]
                    splits += 1
                else:
                    new.append(c)
            C = np.array(new)
        else:  # merge closest pair below merge_dist
            dd = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
            np.fill_diagonal(dd, np.inf)
            i, j = np.unravel_index(dd.argmin(), dd.shape)
            if dd[i, j] < merge_dist and len(C) > 2:
                C = np.vstack([np.delete(C, [i, j], 0), (C[i] + C[j]) / 2])
    # final pass: drop centres that ended up without pixels
    lab = _assign(X, C)
    C, counts = _means(X, lab, len(C))
    C = C[counts > 0]
    return _order_by_brightness(C + off)


def _order_by_brightness(C):
    C = np.asarray(C, np.float32)
    return C[np.argsort(C.mean(1))]


# ---------------------------------------------------------- classification

def _create_like(ds, path, dtype, xsize=None, ysize=None, gt=None):
    drv = gdal.GetDriverByName('GTiff')
    pred = '3' if dtype in (gdal.GDT_Float32, gdal.GDT_Float64) else '2'
    if os.path.exists(path):
        try:
            drv.Delete(path)
        except RuntimeError:
            pass
    out = drv.Create(path, xsize or ds.RasterXSize, ysize or ds.RasterYSize, 1,
                     dtype, GTIFF_OPTS + ['PREDICTOR=' + pred])
    out.SetGeoTransform(gt or ds.GetGeoTransform())
    out.SetProjection(ds.GetProjection())
    return out


def _hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def apply_legend(band, names, colors):
    if not names:
        return
    top = max(names)
    ct = gdal.ColorTable()
    ct.SetColorEntry(0, (0, 0, 0, 0))
    cats = [''] * (top + 1)
    for cid, name in names.items():
        col = (colors or {}).get(cid) or PALETTE[(cid - 1) % len(PALETTE)]
        try:
            rgb = _hex_rgb(col)
        except ValueError:
            rgb = _hex_rgb(PALETTE[(cid - 1) % len(PALETTE)])
        if cid < 256:
            ct.SetColorEntry(int(cid), rgb + (255,))
        cats[cid] = name
    if top < 256:
        band.SetRasterColorTable(ct)
        band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)
    band.SetCategoryNames(cats)


def write_style(path, present=None):
    """Write <raster>.qml so QGIS shows only real classes.

    GeoTIFF always stores a 256-entry colour table; without this sidecar
    QGIS lists every entry (0..255) in the legend.
    """
    ds = gdal.Open(path)
    band = ds.GetRasterBand(1)
    ct = band.GetRasterColorTable()
    cats = band.GetCategoryNames() or []
    if present is None:
        present = np.flatnonzero(_histogram(band))
    entries = []
    for v in sorted(int(c) for c in present if c > 0):
        if ct and v < ct.GetCount():
            r, g, b = ct.GetColorEntry(v)[:3]
        else:
            r, g, b = _hex_rgb(PALETTE[(v - 1) % len(PALETTE)])
        name = cats[v] if v < len(cats) and cats[v] else 'Class %d' % v
        entries.append('      <paletteEntry value="%d" color="#%02x%02x%02x" '
                       'alpha="255" label=%s/>' % (v, r, g, b,
                                                   quoteattr('%d · %s' % (v, name))))
    ds = None
    with open(os.path.splitext(path)[0] + '.qml', 'w', encoding='utf-8') as f:
        f.write("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
                '<qgis styleCategories="Symbology" version="3.44">\n'
                '  <pipe>\n'
                '    <rasterrenderer type="paletted" band="1" opacity="1" '
                'alphaBand="-1" nodataColor="">\n'
                '      <rasterTransparency/>\n'
                '      <colorPalette>\n%s\n      </colorPalette>\n'
                '    </rasterrenderer>\n  </pipe>\n</qgis>\n' % '\n'.join(entries))


def _histogram(band, cancel=_noop, row_weight=None):
    """Pixel count per class value (> 0). With row_weight(r0, h) -> (h,)
    each pixel is weighted by the area of its row (geographic CRS)."""
    counts = np.zeros(1, np.float64 if row_weight else np.int64)
    ny, nx = band.YSize, band.XSize
    rows = _block_rows(nx, 1, band.GetBlockSize()[1], floats=1 << 23)
    for r0 in range(0, ny, rows):
        if cancel():
            raise Cancelled()
        h = min(rows, ny - r0)
        a = band.ReadAsArray(0, r0, nx, h)
        m = (a > 0) & (a < 65536)
        w = None
        if row_weight is not None:
            w = np.broadcast_to(row_weight(r0, h)[:, None], a.shape)[m]
        c = np.bincount(a[m].astype(np.int64), weights=w)
        if len(c) > len(counts):
            counts = np.pad(counts, (0, len(c) - len(counts)))
        counts[:len(c)] += c.astype(counts.dtype)
    return counts


def classify(src, model, out_path, conf_path=None, src_win=None,
             out_size=None, progress=_noop, cancel=_noop):
    """Classify a stack block by block.

    src_win/out_size give a fast resampled preview of a sub-window
    (cols, rows, width, height) / (width, height).
    """
    ds = gdal.Open(src) if isinstance(src, str) else src
    if ds.RasterCount != model.bands:
        raise ValueError('Model expects %d bands, stack has %d.'
                         % (model.bands, ds.RasterCount))
    if src_win or out_size:
        opts = {'format': 'MEM'}
        if src_win:
            opts['srcWin'] = list(src_win)
        if out_size:
            opts['width'], opts['height'] = out_size
        ds = gdal.Translate('', ds, **opts)
        reader = _Reader(ds)
    else:
        reader = _Reader(src if isinstance(src, str) else ds)
    top = int(model.classes.max()) if len(model.classes) else 1
    dtype = gdal.GDT_Byte if top < 256 else gdal.GDT_UInt16
    out = _create_like(ds, out_path, dtype)
    ob = out.GetRasterBand(1)
    ob.SetNoDataValue(0)
    apply_legend(ob, model.names, model.colors)  # must precede pixel writes
    cds = cb = None
    if conf_path:
        cds = _create_like(ds, conf_path, gdal.GDT_Float32)
        cb = cds.GetRasterBand(1)
        cb.SetNoDataValue(-1)
    nx, ny = reader.nx, reader.ny
    rows = _block_rows(nx, reader.bands, reader.block_y)
    seen = np.zeros(top + 1, bool)
    pool = ThreadPoolExecutor(n_threads(), thread_name_prefix='tarski-cpu') \
        if model.method != 'rf' and nx * min(rows, ny) >= 2 * MIN_CHUNK else None
    blocks = _prefetch(lambda r: reader.read(r, min(rows, ny - r)),
                       range(0, ny, rows))
    try:
        for r0, (X, valid) in zip(range(0, ny, rows), blocks):
            if cancel():
                raise Cancelled()
            h = min(rows, ny - r0)
            lab = np.zeros(len(X), np.int32)
            conf = np.full(len(X), -1, np.float32) if cb else None
            if valid.all():
                res = model.predict_parallel(X, pool)
                lab = res[0]
                if cb:
                    conf = res[1]
            elif valid.any():
                lab[valid], c = model.predict_parallel(X[valid], pool)
                if cb:
                    conf[valid] = c
            ob.WriteArray(lab.reshape(h, nx).astype(np.uint16 if top >= 256
                                                    else np.uint8), 0, r0)
            seen[np.unique(lab)] = True
            if cb:
                cb.WriteArray(conf.reshape(h, nx), 0, r0)
            progress(100.0 * (r0 + h) / ny)
    finally:
        blocks.close()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    out.FlushCache()
    out = None
    if cds is not None:
        cds.FlushCache()
        cds = None
    write_style(out_path, np.flatnonzero(seen))
    return out_path


# ------------------------------------------------------------ post-process

def majority_filter(src_path, out_path, size=3, progress=_noop, cancel=_noop):
    """Moving-window majority (SAGA grid_filter Filter_Majority).

    Ties keep the centre pixel's own class, so the filter only changes a
    pixel when another class is strictly more frequent around it.
    """
    from scipy.ndimage import uniform_filter
    size = int(size) | 1
    ds = gdal.Open(src_path)
    band = ds.GetRasterBand(1)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    out = _create_like(ds, out_path, band.DataType)
    ob = out.GetRasterBand(1)
    nd = band.GetNoDataValue()
    if nd is not None:
        ob.SetNoDataValue(nd)
    _copy_legend(band, ob)
    halo = size // 2
    rows = _block_rows(nx, 8, band.GetBlockSize()[1])
    starts = list(range(0, ny, rows))
    local = threading.local()

    def work(r0):
        if cancel():
            raise Cancelled()
        b = getattr(local, 'band', None)
        if b is None:
            local.ds = gdal.Open(src_path)
            b = local.band = local.ds.GetRasterBand(1)
        h = min(rows, ny - r0)
        a0, a1 = max(0, r0 - halo), min(ny, r0 + h + halo)
        a = b.ReadAsArray(0, a0, nx, a1 - a0)
        cls = np.unique(a)
        if nd is not None:
            cls = cls[cls != nd]
        best = np.full(a.shape, -1.0, np.float32)
        res = a.copy()
        for c in cls:
            hit = a == c
            f = uniform_filter(hit.astype(np.float32), size, mode='nearest')
            upd = (f > best + 1e-6) | ((np.abs(f - best) <= 1e-6) & hit)
            best[upd] = f[upd]
            res[upd] = c
        if nd is not None:
            res[a == nd] = nd
        return r0, h, res[r0 - a0:r0 - a0 + h]

    results = _ordered(work, starts, n_threads())
    try:
        for r0, h, block in results:
            ob.WriteArray(block, 0, r0)
            progress(100.0 * (r0 + h) / ny)
    finally:
        results.close()
    out.FlushCache()
    out = None
    write_style(out_path)
    return out_path


def _ordered(fn, items, workers):
    """map() on a thread pool, results in order, bounded look-ahead."""
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        for it in items:
            yield fn(it)
        return
    ex = ThreadPoolExecutor(workers, thread_name_prefix='tarski-cpu')
    try:
        q = deque(ex.submit(fn, it) for it in items[:workers + 1])
        nxt = workers + 1
        while q:
            res = q.popleft().result()
            if nxt < len(items):
                q.append(ex.submit(fn, items[nxt]))
                nxt += 1
            yield res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def sieve(src_path, out_path, threshold=10, connected8=True,
          progress=_noop, cancel=_noop):
    """Remove patches smaller than `threshold` pixels (GDAL sieve)."""
    ds = gdal.Open(src_path)
    band = ds.GetRasterBand(1)
    out = _create_like(ds, out_path, band.DataType)
    ob = out.GetRasterBand(1)
    nd = band.GetNoDataValue()
    if nd is not None:
        ob.SetNoDataValue(nd)
    _copy_legend(band, ob)

    def cb(complete, _msg, _data):
        progress(100.0 * complete)
        return 0 if cancel() else 1

    try:
        gdal.SieveFilter(band, band.GetMaskBand(), ob, int(threshold),
                         8 if connected8 else 4, callback=cb)
    except RuntimeError:
        if cancel():
            out = None
            raise Cancelled()
        raise
    out.FlushCache()
    out = None
    write_style(out_path)
    return out_path


def _copy_legend(src_band, dst_band):
    ct = src_band.GetRasterColorTable()
    if ct:
        dst_band.SetRasterColorTable(ct)
        dst_band.SetRasterColorInterpretation(gdal.GCI_PaletteIndex)
    cats = src_band.GetCategoryNames()
    if cats:
        dst_band.SetCategoryNames(cats)


# ---------------------------------------------------------------- reports

def accuracy_from_pairs(ref, pred):
    ref, pred = np.asarray(ref), np.asarray(pred)
    labels = np.union1d(np.unique(ref), np.unique(pred[pred > 0]))
    k = len(labels)
    cm = np.zeros((k, k), np.int64)  # rows = classified, cols = reference
    m = pred > 0
    if m.any():
        idx = np.searchsorted(labels, pred[m]) * k + np.searchsorted(labels, ref[m])
        cm = np.bincount(idx, minlength=k * k).reshape(k, k).astype(np.int64)
    n = cm.sum()
    oa = np.trace(cm) / n if n else 0.0
    pe = (cm.sum(0) * cm.sum(1)).sum() / float(n * n) if n else 0.0
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 1.0
    with np.errstate(invalid='ignore', divide='ignore'):
        ua = np.diag(cm) / cm.sum(1)
        pa = np.diag(cm) / cm.sum(0)
        f1 = 2 * ua * pa / (ua + pa)
    return {'labels': labels.tolist(), 'matrix': cm, 'overall': float(oa),
            'kappa': float(kappa), 'users': np.nan_to_num(ua).tolist(),
            'producers': np.nan_to_num(pa).tolist(),
            'f1': np.nan_to_num(f1).tolist(), 'samples': int(n),
            'unclassified': int((~m).sum())}


def accuracy(classified_path, rois, cancel=_noop):
    """Confusion matrix of a classified raster against reference ROIs.

    Reference pixels that fall on unclassified (no-data) pixels are reported
    as `unclassified` instead of being silently dropped.
    """
    X, y = extract_samples(classified_path, rois, max_per_class=10 ** 9,
                           cancel=cancel, mask_nodata=False)
    pred = X[:, 0]
    ds = gdal.Open(classified_path)  # keep a reference while using the band
    nd = ds.GetRasterBand(1).GetNoDataValue()
    ds = None
    if nd is not None:
        pred = np.where(pred == nd, 0, pred)
    pred = np.where(np.isfinite(pred), pred, 0)
    return accuracy_from_pairs(y, pred.astype(np.int64))


def _authalic(srs):
    """(R_q^2, phi -> sin(authalic latitude)) for the CRS ellipsoid.

    The area between two parallels on the ellipsoid is exactly
    R_q^2 * dlon * |sin(beta2) - sin(beta1)|.
    """
    a = srs.GetSemiMajor()
    inv_f = srs.GetInvFlattening()
    if not inv_f:  # sphere
        return a * a, np.sin
    f = 1.0 / inv_f
    e2 = f * (2 - f)
    e = math.sqrt(e2)

    def q(s):
        return (1 - e2) * (s / (1 - e2 * s * s) -
                           np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    qp = float(q(np.array(1.0 - 1e-15)))
    return a * a * qp / 2.0, lambda phi: q(np.sin(phi)) / qp


def area_report(path, cancel=_noop):
    """Pixels, hectares and percentage per class.

    In a geographic CRS (degrees) the real cell area depends on latitude, so
    every row is weighted by its exact area on the CRS ellipsoid.
    """
    ds = gdal.Open(path)
    band = ds.GetRasterBand(1)
    gt = ds.GetGeoTransform()
    px = abs(gt[1] * gt[5] - gt[2] * gt[4])
    srs = osr.SpatialReference(wkt=ds.GetProjection()) if ds.GetProjection() else None
    geographic = bool(srs and srs.IsGeographic())
    pixels = _histogram(band, cancel)
    if geographic and gt[2] == 0 and gt[4] == 0:
        R2, sin_beta = _authalic(srs)
        dlon = math.radians(abs(gt[1]))

        def row_area(r0, h):
            lat = np.radians(gt[3] + gt[5] * np.arange(r0, r0 + h + 1))
            lat = np.clip(lat, -math.pi / 2, math.pi / 2)
            return R2 * dlon * np.abs(np.diff(sin_beta(lat)))

        m2 = _histogram(band, cancel, row_area)
        m2 = np.pad(m2, (0, max(0, len(pixels) - len(m2))))
        exact = True
    else:
        unit = srs.GetLinearUnits() if srs and not geographic else 1.0
        m2 = pixels * px * unit * unit
        exact = not geographic
    names = band.GetCategoryNames() or []
    total = pixels.sum()
    rows = []
    for cid in np.flatnonzero(pixels):
        rows.append({'class': int(cid),
                     'name': names[cid] if cid < len(names) else '',
                     'pixels': int(pixels[cid]), 'area_m2': float(m2[cid]),
                     'area_ha': float(m2[cid] / 1e4),
                     'percent': float(100.0 * pixels[cid] / total)})
    return {'rows': rows, 'geographic': geographic and not exact,
            'geodesic': geographic and exact}
