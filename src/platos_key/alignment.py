"""A centered Procrustes fit with one scale, using rows for observations."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd


@dataclass
class Alignment:
    source_mean: np.ndarray
    target_mean: np.ndarray
    rotation: np.ndarray
    scale: float

    def __call__(self, states):
        return self.target_mean + self.displacement(states - self.source_mean)

    def displacement(self, vector):
        return self.scale * (vector @ self.rotation)


@dataclass
class AnalyzedAlignment:
    """Procrustes fit with identifiable-subspace decomposition for n < d regimes."""
    full: Alignment
    supported: Alignment
    nullspace: Alignment
    rank: int
    singular_values: np.ndarray
    source_singular_values: np.ndarray
    target_singular_values: np.ndarray
    u_cross: np.ndarray
    vt_cross: np.ndarray
    vt_source: np.ndarray
    rtol: float

    def vector_diagnostics(self, donor_vec, native_target_vec=None, ks=(16, 32, 64, 128, 256)):
        """Decompose a donor displacement into anchor-pinned vs nullspace components."""
        d = np.asarray(donor_vec, dtype=np.float64)
        norm_sq = float(d @ d)
        norm = float(np.sqrt(norm_sq))
        r = self.rank
        pinned_proj = d @ self.u_cross[:, :r]
        pinned_energy = float(pinned_proj @ pinned_proj) / norm_sq
        null_energy = max(0.0, 1.0 - pinned_energy)
        rx = int(np.sum(self.source_singular_values > self.rtol * self.source_singular_values[0]))
        src_proj = d @ self.vt_source[:rx].T
        src_span_energy = float(src_proj @ src_proj) / norm_sq
        cross_topk = {}
        source_topk = {}
        cos_topk = {}
        for k in ks:
            kk = min(k, r)
            pk = d @ self.u_cross[:, :kk]
            cross_topk[str(k)] = float(pk @ pk) / norm_sq
            kx = min(k, rx)
            sk = d @ self.vt_source[:kx].T
            source_topk[str(k)] = float(sk @ sk) / norm_sq
            if native_target_vec is not None:
                mapped_k = self.full.scale * ((d @ self.u_cross[:, :kk]) @ self.vt_cross[:kk, :])
                cos_topk[str(k)] = _cosine(mapped_k, native_target_vec)
        out = {
            "rank": r,
            "source_rank": rx,
            "cross_participation_ratio": _participation_ratio(self.singular_values[:r]),
            "cross_effective_rank": _entropy_rank(self.singular_values[:r]),
            "source_participation_ratio": _participation_ratio(self.source_singular_values[:rx]),
            "target_participation_ratio": _participation_ratio(
                self.target_singular_values[self.target_singular_values > self.rtol * self.target_singular_values[0]]
            ),
            "scale": float(self.full.scale),
            "pinned_energy_fraction": pinned_energy,
            "pinned_norm_fraction": float(np.sqrt(pinned_energy)),
            "nullspace_energy_fraction": null_energy,
            "source_span_energy_fraction": src_span_energy,
            "cross_topk_energy": cross_topk,
            "source_topk_energy": source_topk,
        }
        v_full = self.full.displacement(d)
        v_supp = self.supported.displacement(d)
        v_null = self.nullspace.displacement(d)
        out["unnormalized_norm_full"] = float(np.linalg.norm(v_full))
        out["unnormalized_norm_supported"] = float(np.linalg.norm(v_supp))
        out["unnormalized_norm_nullspace"] = float(np.linalg.norm(v_null))
        if native_target_vec is not None:
            nat = np.asarray(native_target_vec, dtype=np.float64)
            nat_norm = float(np.linalg.norm(nat))
            out["unnormalized_norm_ratio_full"] = out["unnormalized_norm_full"] / nat_norm
            out["unnormalized_norm_ratio_supported"] = out["unnormalized_norm_supported"] / nat_norm
            out["cosine_full"] = _cosine(v_full, nat)
            out["cosine_supported"] = _cosine(v_supp, nat)
            out["cosine_nullspace"] = _cosine(v_null, nat)
            out["cosine_topk"] = cos_topk
        return out


def _cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float((a @ b) / (na * nb))


def _participation_ratio(sv):
    e = np.square(sv, dtype=np.float64)
    total = float(e.sum())
    if total <= 0.0:
        return 0.0
    return float((total * total) / np.sum(e * e))


def _entropy_rank(sv):
    e = np.square(sv, dtype=np.float64)
    total = float(e.sum())
    if total <= 0.0:
        return 0.0
    p = e / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def fit_analyzed(source, target, *, rtol=1e-8, shuffle=None):
    """Fit Procrustes and split R into anchor-supported U_r V_r^T and nullspace completion."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    scale = float(np.linalg.norm(y) / np.linalg.norm(x))
    if shuffle is not None:
        y = y[shuffle.permutation(len(y))]
    _, sx, vt_x = svd(x, full_matrices=False)
    sy = svd(y, full_matrices=False, compute_uv=False)
    u, s, vt = svd(x.T @ y, full_matrices=False)
    rank = int(np.sum(s > rtol * s[0]))
    r_full = u @ vt
    r_supp = u[:, :rank] @ vt[:rank, :]
    r_null = r_full - r_supp
    return AnalyzedAlignment(
        full=Alignment(source_mean, target_mean, r_full, scale),
        supported=Alignment(source_mean, target_mean, r_supp, scale),
        nullspace=Alignment(source_mean, target_mean, r_null, scale),
        rank=rank,
        singular_values=s,
        source_singular_values=sx,
        target_singular_values=sy,
        u_cross=u,
        vt_cross=vt,
        vt_source=vt_x,
        rtol=rtol,
    )


def fit(source, target, *, shuffle=None, random=None):
    """Align corresponding rows or build a control with the same means and scale."""
    source = source.astype(np.float64)
    target = target.astype(np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    scale = np.linalg.norm(y) / np.linalg.norm(x)
    if random is not None:
        wide, narrow = max(x.shape[1], y.shape[1]), min(x.shape[1], y.shape[1])
        q, r = np.linalg.qr(random.standard_normal((wide, narrow)))
        q = q * np.where(np.diag(r) < 0, -1, 1)
        rotation = q if x.shape[1] >= y.shape[1] else q.T
    else:
        if shuffle is not None:
            y = y[shuffle.permutation(len(y))]
        u, _, vt = svd(x.T @ y, full_matrices=False)
        rotation = u @ vt
    return Alignment(source_mean, target_mean, rotation, scale)
