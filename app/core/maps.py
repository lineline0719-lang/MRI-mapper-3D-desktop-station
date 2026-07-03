from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.core.dicom import DicomImage


def _fit_decay(x_values: np.ndarray, stack: np.ndarray, slope_to_value: str) -> np.ndarray:
    """Fit ln(signal) = intercept + slope * x for each pixel."""
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(stack, dtype=np.float64)

    if y.ndim != 3:
        raise ValueError("stack must be shaped as (measurements, rows, columns)")
    if len(x) != y.shape[0]:
        raise ValueError("x_values length must match the number of measurements")
    if len(np.unique(x)) < 2:
        raise ValueError("at least two unique measurement values are required")

    valid = np.isfinite(y) & (y > 0)
    log_y = np.zeros_like(y, dtype=np.float64)
    np.log(np.where(valid, y, 1.0), out=log_y)

    n = valid.sum(axis=0).astype(np.float64)
    sx = (valid * x[:, None, None]).sum(axis=0)
    sy = (valid * log_y).sum(axis=0)
    sxx = (valid * (x[:, None, None] ** 2)).sum(axis=0)
    sxy = (valid * x[:, None, None] * log_y).sum(axis=0)

    denom = n * sxx - sx * sx
    slope = np.full(y.shape[1:], np.nan, dtype=np.float64)
    ok = (n >= 2) & (np.abs(denom) > 1e-12)
    slope[ok] = (n[ok] * sxy[ok] - sx[ok] * sy[ok]) / denom[ok]

    out = np.full_like(slope, np.nan)
    neg = slope < 0
    if slope_to_value == "t2":
        out[ok & neg] = -1.0 / slope[ok & neg]
    elif slope_to_value == "adc":
        out[ok & neg] = -slope[ok & neg]
    else:
        raise ValueError(f"unknown slope mode: {slope_to_value}")
    return out


def compute_t2_map(echo_times_ms: list[float], stack: np.ndarray) -> np.ndarray:
    return _fit_decay(np.asarray(echo_times_ms, dtype=np.float64), stack, "t2")


def compute_adc_map(b_values: list[float], stack: np.ndarray) -> np.ndarray:
    return _fit_decay(np.asarray(b_values, dtype=np.float64), stack, "adc")


def compute_t1_ir_map(
    inversion_times_ms: list[float],
    stack: np.ndarray,
    t1_min_ms: float = 20.0,
    t1_max_ms: float = 5000.0,
    samples: int = 240,
) -> np.ndarray:
    """Fit a magnitude inversion-recovery model: S(TI)=abs(M0*(1-2*exp(-TI/T1)))."""
    ti = np.asarray(inversion_times_ms, dtype=np.float64)
    y = np.asarray(stack, dtype=np.float64)

    if y.ndim != 3:
        raise ValueError("stack must be shaped as (measurements, rows, columns)")
    if len(ti) != y.shape[0]:
        raise ValueError("inversion_times_ms length must match the number of measurements")
    if len(np.unique(ti)) < 3:
        raise ValueError("T1 IR fitting needs at least three unique inversion times")
    if t1_min_ms <= 0 or t1_max_ms <= t1_min_ms:
        raise ValueError("invalid T1 search range")

    valid = np.isfinite(y) & (y > 0)
    observed = np.where(valid, y, 0.0).reshape(y.shape[0], -1)
    valid_flat = valid.reshape(y.shape[0], -1)
    t1_candidates = np.geomspace(t1_min_ms, t1_max_ms, samples)

    best_error = np.full(observed.shape[1], np.inf, dtype=np.float64)
    best_t1 = np.full(observed.shape[1], np.nan, dtype=np.float64)

    for candidate in t1_candidates:
        basis = np.abs(1.0 - 2.0 * np.exp(-ti / candidate))[:, None]
        basis = np.where(valid_flat, basis, 0.0)
        denom = np.sum(basis * basis, axis=0)
        ok = denom > 1e-12
        m0 = np.zeros_like(denom)
        m0[ok] = np.sum(basis[:, ok] * observed[:, ok], axis=0) / denom[ok]
        residual = np.where(valid_flat, observed - basis * m0[None, :], 0.0)
        error = np.sum(residual * residual, axis=0)
        improved = ok & (valid_flat.sum(axis=0) >= 3) & (error < best_error)
        best_error[improved] = error[improved]
        best_t1[improved] = candidate

    return best_t1.reshape(y.shape[1:])


def _get_roi_bounds(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
    h, w = image.shape
    cx0 = min(max(0, x0), w)
    cx1 = min(max(0, x1), w)
    cy0 = min(max(0, y0), h)
    cy1 = min(max(0, y1), h)
    left, right = sorted((cx0, cx1))
    top, bottom = sorted((cy0, cy1))
    return left, right, top, bottom


def roi_stats(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> dict[str, float]:
    left, right, top, bottom = _get_roi_bounds(image, x0, y0, x1, y1)
    region = image[top:bottom, left:right]
    valid = region[np.isfinite(region)]
    if valid.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "count": int(valid.size),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
    }


def circular_roi_stats(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> dict[str, float]:
    left, right, top, bottom = _get_roi_bounds(image, x0, y0, x1, y1)
    if left == right or top == bottom:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}

    region = image[top:bottom, left:right]
    yy, xx = np.ogrid[top:bottom, left:right]
    center_x = (left + right - 1) / 2.0
    center_y = (top + bottom - 1) / 2.0
    radius_x = max((right - left) / 2.0, 1e-6)
    radius_y = max((bottom - top) / 2.0, 1e-6)
    mask = ((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2 <= 1.0
    valid = region[mask & np.isfinite(region)]
    if valid.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "count": int(valid.size),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
    }


def polygon_roi_stats(image: np.ndarray, points: list[tuple[int, int]]) -> dict[str, float]:
    """Calculate statistics of a polygonal ROI.
    points: list of (x, y) coordinates in pixel space.
    """
    if len(points) < 3:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}

    h, w = image.shape
    from PIL import Image, ImageDraw
    
    # 2値マスク画像の作成
    mask_img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    
    # [x0, y0, x1, y1, ...] のフラット配列にして描画
    flat_points = []
    for x, y in points:
        flat_points.extend([x, y])
    draw.polygon(flat_points, fill=1)
    
    # numpyブーリアン配列へ変換
    mask = np.array(mask_img, dtype=bool)
    
    # マスク領域内の有効画素を抽出
    valid = image[mask & np.isfinite(image)]
    if valid.size == 0:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
        
    return {
        "count": int(valid.size),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
    }


def build_measurement_stack(
    images: list[DicomImage],
    kind: str,
    slice_index: int,
) -> tuple[list[float], np.ndarray]:
    """kind（t1/t2/adc）に応じて測定値とピクセルスタックを構築する。

    Parameters
    ----------
    images:
        同一シリーズの DicomImage リスト。
    kind:
        ``"t1"`` / ``"t2"`` / ``"adc"`` のいずれか。
    slice_index:
        複数スライスがある場合に使用するスライス番号。

    Returns
    -------
    values:
        ソート済みの測定値リスト（TI / TE / b値）。
    stack:
        shape = (len(values), rows, cols) の ndarray。
    """
    grouped: dict[float, list[DicomImage]] = {}
    for image in images:
        if kind == "t1":
            raw = image.inversion_time
        elif kind == "t2":
            raw = image.echo_time
        else:
            raw = image.b_value
        if raw is not None:
            grouped.setdefault(float(raw), []).append(image)

    values = sorted(grouped)
    label = {"t1": "TI", "t2": "TE", "adc": "b値"}.get(kind, "測定値")
    minimum = 3 if kind == "t1" else 2
    if len(values) < minimum:
        raise ValueError(f"{kind.upper()}計算には{minimum}つ以上の{label}が必要です")

    arrays = []
    for value in values:
        candidates = grouped[value]
        idx = min(max(slice_index, 0), len(candidates) - 1)
        arrays.append(candidates[idx].pixels)
    return values, np.stack(arrays, axis=0)
