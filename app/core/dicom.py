from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pydicom

@dataclass
class DicomImage:
    path: Path
    series_uid: str
    series_description: str
    instance_number: int
    rows: int
    columns: int
    echo_time: float | None
    inversion_time: float | None
    b_value: float | None
    position: tuple[float, float, float] | None
    pixels: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

def _safe_float(ds: pydicom.Dataset, tag: str, default: float | None = None) -> float | None:
    """DICOMデータセットから指定のタグ値を安全にfloatに変換して取得する。"""
    if tag not in ds:
        return default
    val = ds[tag].value
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _safe_int(ds: pydicom.Dataset, tag: str, default: int = 0) -> int:
    """DICOMデータセットから指定のタグ値を安全にintに変換して取得する。"""
    if tag not in ds:
        return default
    val = ds[tag].value
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def read_dicom(path: Path) -> DicomImage:
    # force=Trueを指定して、プリアンブル/マジックナンバーのない簡易DICOMファイルも読み込めるようにする
    ds = pydicom.dcmread(path, force=True)
    
    # 必須パラメータの取得
    rows = _safe_int(ds, "Rows", 0)
    columns = _safe_int(ds, "Columns", 0)
    if rows <= 0 or columns <= 0:
        raise ValueError("missing image dimensions")
        
    # ピクセルデータの取得とRescale（傾き・切片）の適用
    if "PixelData" not in ds:
        raise ValueError("missing PixelData")
    
    # pydicomがデコードするのに必要なタグが簡易DICOMファイルで欠落している場合、デフォルト値を補う
    if "PhotometricInterpretation" not in ds:
        ds.PhotometricInterpretation = "MONOCHROME2"
    if "SamplesPerPixel" not in ds:
        ds.SamplesPerPixel = 1
    
    pixels = ds.pixel_array.astype(np.float32)
    slope = _safe_float(ds, "RescaleSlope", 1.0)
    intercept = _safe_float(ds, "RescaleIntercept", 0.0)
    pixels = pixels * slope + intercept
    
    # メタデータの抽出
    series_uid = str(getattr(ds, "SeriesInstanceUID", "unknown-series"))
    series_description = str(getattr(ds, "SeriesDescription", "Untitled MRI series"))
    instance_number = _safe_int(ds, "InstanceNumber", 0)

    # 各種パラメータの安全な取得
    echo_time = _safe_float(ds, "EchoTime")
    inversion_time = _safe_float(ds, "InversionTime")
    b_value = _safe_float(ds, "DiffusionBValue")
    
    position = None
    if "ImagePositionPatient" in ds:
        pos = ds.ImagePositionPatient
        try:
            position = (float(pos[0]), float(pos[1]), float(pos[2]))
        except (ValueError, IndexError, TypeError):
            position = None

    # transfer_syntaxの安全な取得
    transfer_syntax = "unknown"
    if hasattr(ds, "file_meta") and ds.file_meta is not None:
        transfer_syntax = str(getattr(ds.file_meta, "TransferSyntaxUID", "unknown"))

    # ピクセルサイズとスライス間隔の安全な取得
    pixel_spacing = [1.0, 1.0]
    if "PixelSpacing" in ds:
        try:
            ps = ds.PixelSpacing
            pixel_spacing = [float(ps[0]), float(ps[1])]
        except (ValueError, TypeError, IndexError):
            pass

    slice_spacing = _safe_float(ds, "SpacingBetweenSlices")
    if slice_spacing is None:
        slice_spacing = _safe_float(ds, "SliceThickness", 1.0)

    return DicomImage(
        path=path,
        series_uid=series_uid,
        series_description=series_description,
        instance_number=instance_number,
        rows=rows,
        columns=columns,
        echo_time=echo_time,
        inversion_time=inversion_time,
        b_value=b_value,
        position=position,
        pixels=pixels,
        metadata={
            "transfer_syntax": transfer_syntax,
            "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
            "rescale_slope": slope,
            "rescale_intercept": intercept,
            "pixel_spacing": pixel_spacing,
            "slice_spacing": slice_spacing,
        },
    )

def load_dicom_folder(folder: Path) -> dict[str, list[DicomImage]]:
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"folder does not exist: {folder}")

    series: dict[str, list[DicomImage]] = {}
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        try:
            image = read_dicom(path)
        except Exception:
            # 読み込めないファイルはスキップ
            continue
        series.setdefault(image.series_uid, []).append(image)

    for images in series.values():
        images.sort(key=lambda item: (item.instance_number, item.position or (0.0, 0.0, 0.0), str(item.path)))
    if not series:
        raise ValueError("no supported DICOM images were found")
    return series
