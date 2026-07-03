from __future__ import annotations

import csv
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING

import numpy as np

from app.core.maps import circular_roi_stats, roi_stats, polygon_roi_stats

if TYPE_CHECKING:
    from app.gui.desktop import MRIWorkbench

# ROI 色テーブル
_COLOR_NORMAL = "#32d74b"    # 緑：非選択
_COLOR_SELECTED = "#ffd60a"  # 黄：選択中


class ROIManager:
    """ROI の描画・統計・インタラクションを管理するクラス。

    ROI 固有の内部状態はこのクラスに保持する。
    タイル横断的な状態（tile_rois, collected_rois など）は app 側に保持。
    """

    def __init__(self, app: MRIWorkbench) -> None:
        self.app = app
        # ── ROI 固有の内部状態 ──────────────────────────────────────────────
        self.active_roi_index: int | None = None       # アクティブタイル内の選択ROIインデックス
        self.roi_canvas_ids: list[int] = []            # キャンバス上のROI描画ID
        self.roi_action: str | None = None             # "draw" | "move" | None
        self.roi_start: tuple[int, int] | None = None  # 描画開始キャンバス座標
        self.roi_move_start: tuple[int, int] | None = None   # 移動開始ピクセル座標
        self.roi_move_original: dict | None = None     # 移動前ROIジオメトリのコピー
        self._roi_maybe_start: tuple[int, int] | None = None  # ドラッグ判定用候補座標
        self._drawing_rect_id: int | None = None       # 描画中の一時矩形キャンバスID

    # ── アクティブタイルROIへのアクセサ ────────────────────────────────────

    def _active_tile_rois(self) -> list[dict]:
        """アクティブタイルの ROI リストを返す（なければ空リスト）。"""
        idx = self.app.active_tile
        if idx is None or not (0 <= idx < len(self.app.tile_rois)):
            return []
        return self.app.tile_rois[idx]

    def _active_roi_geom(self) -> dict | None:
        """現在選択中の ROI ジオメトリを返す。なければ None。"""
        rois = self._active_tile_rois()
        if self.active_roi_index is None or not (0 <= self.active_roi_index < len(rois)):
            return None
        return rois[self.active_roi_index]

    def _array_for_active_tile(self) -> np.ndarray | None:
        """アクティブタイルに割り当てられたシリーズ・スライスの配列を返す。

        _current_array() との違い: リストボックス選択ではなく、
        タイル固有のシリーズ割り当てを参照する。
        マップ表示中はマップを優先する。
        """
        # マップ表示中は常にマップを返す
        if self.app.current_source == "map" and self.app.current_map is not None:
            return self.app.current_map
        # アクティブタイルのシリーズ・スライスから配列を取得
        tile_idx = self.app.active_tile
        if tile_idx is not None and 0 <= tile_idx < len(self.app.tile_assignments):
            assign = self.app.tile_assignments[tile_idx]
            uid = assign.get("series_uid")
            if uid and uid in self.app.series:
                images = self.app.series[uid]
                if images:
                    slice_idx = int(assign.get("slice_index", 0))
                    slice_idx = min(max(0, slice_idx), len(images) - 1)
                    return images[slice_idx].pixels
        # フォールバック: リストボックス選択のシリーズ
        return self.app._current_array()

    # ── 座標変換 ────────────────────────────────────────────────────────────


    def _get_tile_size(self, tile_idx: int | None) -> tuple[int, int]:
        if tile_idx is None:
            return 256, 256
        if self.app.current_source == "map" and self.app.current_map is not None:
            h, w = self.app.current_map.shape[:2]
            return w, h
        if 0 <= tile_idx < len(self.app.tile_assignments):
            assign = self.app.tile_assignments[tile_idx]
            uid = assign.get("series_uid")
            if uid and uid in self.app.series:
                imgs = self.app.series[uid]
                if imgs:
                    return imgs[0].columns, imgs[0].rows
        # Fallback to current image
        if self.app.current_image is not None:
            h, w = self.app.current_image.shape[:2]
            return w, h
        return 256, 256

    def _get_tile_zoom(self, tile_idx: int | None) -> float:
        if tile_idx is None:
            return 1.0
        if 0 <= tile_idx < len(self.app.tile_assignments):
            return float(self.app.tile_assignments[tile_idx].get("zoom", 1.0))
        return 1.0

    def _tile_origin_in_composite(self) -> tuple[float, float]:
        """アクティブタイルの合成画像内原点（ピクセル）を返す。
        1x1 レイアウトや layout 未設定時は (0, 0)。
        """
        layout = getattr(self.app, "_last_tile_layout", None)
        if layout is None:
            return (0.0, 0.0)
        tile_origins = layout.get("tile_origins")
        if not tile_origins:
            return (0.0, 0.0)
        idx = self.app.active_tile
        if idx is None or not (0 <= idx < len(tile_origins)):
            return (0.0, 0.0)
        return float(tile_origins[idx][0]), float(tile_origins[idx][1])

    def _canvas_to_pixel(self, x: int, y: int) -> tuple[int, int]:
        """キャンバス座標 → アクティブタイルのピクセル座標"""
        origin = getattr(self.app.canvas, "image_origin", (0, 0))
        tx, ty = self._tile_origin_in_composite()
        px_disp = (x - origin[0]) / max(self.app.display_scale, 1e-6) - tx
        py_disp = (y - origin[1]) / max(self.app.display_scale, 1e-6) - ty
        
        tile_idx = self.app.active_tile
        zoom = self._get_tile_zoom(tile_idx)
        w, h = self._get_tile_size(tile_idx)
        
        px = w / 2.0 + (px_disp - w / 2.0) / max(zoom, 1e-6)
        py = h / 2.0 + (py_disp - h / 2.0) / max(zoom, 1e-6)
        return int(round(px)), int(round(py))

    def _pixel_to_canvas(self, x: int | float, y: int | float) -> tuple[int, int]:
        """アクティブタイルのピクセル座標 → キャンバス座標"""
        origin = getattr(self.app.canvas, "image_origin", (0, 0))
        tx, ty = self._tile_origin_in_composite()
        
        tile_idx = self.app.active_tile
        zoom = self._get_tile_zoom(tile_idx)
        w, h = self._get_tile_size(tile_idx)
        
        px_disp = w / 2.0 + (float(x) - w / 2.0) * zoom
        py_disp = h / 2.0 + (float(y) - h / 2.0) * zoom
        
        cx = int(origin[0] + (px_disp + tx) * self.app.display_scale)
        cy = int(origin[1] + (py_disp + ty) * self.app.display_scale)
        return cx, cy



    def _roi_index_at(self, canvas_x: int, canvas_y: int) -> int | None:
        """キャンバス座標がアクティブタイルのどの ROI 内にあるか返す。なければ None。
        選択中のROIを優先してチェックする。
        """
        rois = self._active_tile_rois()
        if not rois:
            return None
        px, py = self._canvas_to_pixel(canvas_x, canvas_y)
        # 選択中 ROI を優先してチェック
        order = []
        if self.active_roi_index is not None:
            order.append(self.active_roi_index)
        order += [i for i in range(len(rois)) if i != self.active_roi_index]
        for i in order:
            roi = rois[i]
            x0 = int(roi["x0"])
            y0 = int(roi["y0"])
            x1 = int(roi["x1"])
            y1 = int(roi["y1"])
            left, right = sorted((x0, x1))
            top, bottom = sorted((y0, y1))
            if not (left <= px <= right and top <= py <= bottom):
                continue
            if roi.get("shape") == "polygon":
                pts = roi.get("points", [])
                inside = False
                n = len(pts)
                if n > 0:
                    p1x, p1y = pts[0]
                    for k in range(n + 1):
                        p2x, p2y = pts[k % n]
                        if py > min(p1y, p2y):
                            if py <= max(p1y, p2y):
                                if px <= max(p1x, p2x):
                                    if p1y != p2y:
                                        xinters = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                                    if p1x == p2x or px <= xinters:
                                        inside = not inside
                        p1x, p1y = p2x, p2y
                if inside:
                    return i
            elif roi.get("shape") == "circle":
                cx = (left + right) / 2.0
                cy = (top + bottom) / 2.0
                rx = max((right - left) / 2.0, 1e-6)
                ry = max((bottom - top) / 2.0, 1e-6)
                if ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0:
                    return i
            else:
                return i
        return None

    # ── ROI 描画 ────────────────────────────────────────────────────────────

    def draw_all_rois(self) -> None:
        """アクティブタイルの全 ROI をキャンバスに描画する。"""
        # 既存の ROI キャンバスアイテムを一括削除
        for cid in self.roi_canvas_ids:
            try:
                self.app.canvas.delete(cid)
            except Exception:
                pass
        self.roi_canvas_ids = []

        rois = self._active_tile_rois()
        for i, roi in enumerate(rois):
            color = _COLOR_SELECTED if i == self.active_roi_index else _COLOR_NORMAL
            shape = str(roi.get("shape", "rectangle"))
            x0, y0 = self._pixel_to_canvas(roi["x0"], roi["y0"])
            
            if shape == "polygon":
                canvas_pts = []
                for px, py in roi.get("points", []):
                    cx, cy = self._pixel_to_canvas(px, py)
                    canvas_pts.extend([cx, cy])
                if len(canvas_pts) >= 4:
                    cid = self.app.canvas.create_polygon(canvas_pts, outline=color, fill="", width=2)
                    self.roi_canvas_ids.append(cid)
            else:
                x1, y1 = self._pixel_to_canvas(roi["x1"], roi["y1"])
                if shape == "circle":
                    cid = self.app.canvas.create_oval(x0, y0, x1, y1, outline=color, width=2)
                else:
                    cid = self.app.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)
                self.roi_canvas_ids.append(cid)
                
            # ラベルを ROI 内左上に表示
            label = roi.get("label", f"ROI {i + 1}")
            lx = x0 + 4
            ly = y0 + 12
            txt_id = self.app.canvas.create_text(lx, ly, text=label, fill=color, anchor="nw", font=("", 9, "bold"))
            self.roi_canvas_ids.append(txt_id)

        # アクティブタイル枠を常に最前面に保つ
        try:
            self.app._draw_active_tile_border()
        except Exception:
            pass

    # ── ROI 移動 ────────────────────────────────────────────────────────────

    def _move_roi_to(self, canvas_x: int, canvas_y: int) -> None:
        """選択中の ROI をドラッグ移動する。"""
        if self.roi_move_start is None or self.roi_move_original is None:
            return
        if self.active_roi_index is None:
            return
        rois = self._active_tile_rois()
        if not (0 <= self.active_roi_index < len(rois)):
            return
        px, py = self._canvas_to_pixel(canvas_x, canvas_y)
        dx = px - self.roi_move_start[0]
        dy = py - self.roi_move_start[1]
        if self.roi_move_original.get("shape") == "polygon":
            new_pts = [(opx + dx, opy + dy) for opx, opy in self.roi_move_original.get("points", [])]
            rois[self.active_roi_index] = {
                **self.roi_move_original,
                "points": new_pts,
                "x0": min(x for x, y in new_pts),
                "y0": min(y for x, y in new_pts),
                "x1": max(x for x, y in new_pts),
                "y1": max(y for x, y in new_pts),
            }
        else:
            rois[self.active_roi_index] = {
                **self.roi_move_original,
                "x0": int(self.roi_move_original["x0"]) + dx,
                "y0": int(self.roi_move_original["y0"]) + dy,
                "x1": int(self.roi_move_original["x1"]) + dx,
                "y1": int(self.roi_move_original["y1"]) + dy,
            }
        self.draw_all_rois()

    # ── ROI 統計 ────────────────────────────────────────────────────────────

    def update_roi_stats(self) -> None:
        """選択中の ROI の統計を計算して UI を更新する。"""
        array = self._array_for_active_tile()
        geom = self._active_roi_geom()
        if array is None or geom is None:
            return
        shape = str(geom.get("shape", "rectangle"))
        x0 = int(geom["x0"])
        y0 = int(geom["y0"])
        x1 = int(geom["x1"])
        y1 = int(geom["y1"])
        if shape == "polygon":
            stats = polygon_roi_stats(array, geom.get("points", []))
        elif shape == "circle":
            stats = circular_roi_stats(array, x0, y0, x1, y1)
        else:
            stats = roi_stats(array, x0, y0, x1, y1)
        label = geom.get(
            "label",
            f"ROI {self.active_roi_index + 1}" if self.active_roi_index is not None else "ROI",
        )
        text = (
            f"{label}  {shape}  n={stats['count']}"
            f"  mean={stats['mean']:.5g}"
            f"  std={stats['std']:.5g}"
            f"  min={stats['min']:.5g}"
            f"  max={stats['max']:.5g}"
        )
        self.app.status_var.set(text)
        self.app.roi_text.set(text)
        # series_uid / slice_index はアクティブタイルの割り当てから取得
        tile_idx = self.app.active_tile
        if tile_idx is not None and 0 <= tile_idx < len(self.app.tile_assignments):
            assign = self.app.tile_assignments[tile_idx]
            series_uid = str(assign.get("series_uid", ""))
            slice_index = int(assign.get("slice_index", 0))
        else:
            series_uid = self.app.current_series_uid or ""
            slice_index = self.app.slice_var.get()
        self.app.last_roi = {
            "label": label,
            "shape": shape,
            "source": self.app.current_source,
            "series_uid": series_uid,
            "slice_index": slice_index,
            "map_kind": self.app.map_kind.get() if self.app.current_source == "map" else "",
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            **stats,
        }

    def _update_roi_listbox(self) -> None:
        """右パネルの ROI リストボックスを全 ROI 分で更新する。"""
        lb = getattr(self.app, "roi_listbox", None)
        if lb is None:
            return
        lb.delete(0, tk.END)
        rois = self._active_tile_rois()
        array = self._array_for_active_tile()
        for i, roi in enumerate(rois):
            label = roi.get("label", f"ROI {i + 1}")
            if array is not None:
                shape = roi.get("shape", "rectangle")
                x0, y0 = int(roi["x0"]), int(roi["y0"])
                x1, y1 = int(roi["x1"]), int(roi["y1"])
                try:
                    if shape == "polygon":
                        stats = polygon_roi_stats(array, roi.get("points", []))
                    elif shape == "circle":
                        stats = circular_roi_stats(array, x0, y0, x1, y1)
                    else:
                        stats = roi_stats(array, x0, y0, x1, y1)
                    entry = f"{label}  n={stats['count']}  {stats['mean']:.4g} ± {stats['std']:.4g}"
                except Exception:
                    entry = label
            else:
                entry = label
            lb.insert(tk.END, entry)
        # リストボックスの選択状態をキャンバスと同期
        if self.active_roi_index is not None and 0 <= self.active_roi_index < lb.size():
            lb.selection_clear(0, tk.END)
            lb.selection_set(self.active_roi_index)
            lb.see(self.active_roi_index)

    def select_roi_by_listbox(self, event: tk.Event) -> None:
        """リストボックスの選択イベントに応じて ROI をアクティブにする。"""
        lb = event.widget
        sel = lb.curselection()
        if not sel:
            return
        self.active_roi_index = sel[0]
        self.draw_all_rois()
        self.update_roi_stats()

    def delete_selected_roi(self) -> None:
        """選択中の ROI を削除する。"""
        if self.app.active_tile is None or self.active_roi_index is None:
            return
        rois = self._active_tile_rois()
        if not (0 <= self.active_roi_index < len(rois)):
            return
        rois.pop(self.active_roi_index)
        # 削除後にラベルを振り直す
        for i, roi in enumerate(rois):
            roi["label"] = f"ROI {i + 1}"
        # インデックスを更新
        if not rois:
            self.active_roi_index = None
        elif self.active_roi_index >= len(rois):
            self.active_roi_index = len(rois) - 1
        self.draw_all_rois()
        self.update_roi_stats()
        self._update_roi_listbox()
        if not rois:
            self.app.roi_text.set("画像上でドラッグするとROI統計を表示します")

    # ── マウスイベントハンドラ ──────────────────────────────────────────────

    def start_roi(self, event: tk.Event) -> None:
        """クリック開始：タイル選択 / ROI 選択 / 描画開始を判定する。"""
        # Deleteキーが効くようにキャンバスにフォーカスを移す
        try:
            self.app.canvas.focus_set()
        except Exception:
            pass

        cols = int(self.app.display_cols.get())
        rows = int(self.app.display_rows.get())
        idx = self.app._tile_index_at_canvas_coords(event.x, event.y)
        if idx is None:
            origin = getattr(self.app.canvas, "image_origin", (0, 0))
            cx, cy = event.x - origin[0], event.y - origin[1]
            if cx >= 0 and cy >= 0:
                canvas_w = max(1, self.app.canvas.winfo_width())
                canvas_h = max(1, self.app.canvas.winfo_height())
                grid_w = canvas_w // cols
                grid_h = canvas_h // rows
                col = min(max(0, int(cx // grid_w)), cols - 1)
                row = min(max(0, int(cy // grid_h)), rows - 1)
                idx = row * cols + col

        if idx is not None and 0 <= idx < len(self.app.tile_assignments):
            # タイルが切り替わる場合は ROI 選択をリセット
            if idx != self.app.active_tile:
                self.active_roi_index = None
            self.app.active_tile = idx
            try:
                self.app._draw_active_tile_border()
            except Exception:
                pass
            self.draw_all_rois()
            self._update_roi_listbox()
            # アクティブタイルの情報をUIへ同期
            try:
                self.app._sync_ui_to_active_tile()
            except Exception:
                pass

        # 既存 ROI 内クリック → 選択・移動モードへ (多角形描画中を除く)
        if self.roi_action != "draw":
            hit = self._roi_index_at(event.x, event.y)
            if hit is not None:
                self.active_roi_index = hit
                self.draw_all_rois()
                self.update_roi_stats()
                self._update_roi_listbox()
                self.roi_action = "move"
                self.roi_move_start = self._canvas_to_pixel(event.x, event.y)
                self.roi_move_original = dict(self._active_tile_rois()[hit])
                self._roi_maybe_start = None
                return

        # 多角形描画中のクリック処理
        if self.app.roi_shape.get() == "polygon":
            px, py = self._canvas_to_pixel(event.x, event.y)
            if self.roi_action != "draw":
                self.roi_action = "draw"
                self.drawing_poly_points = [(px, py)]
                self.app.canvas.bind("<Motion>", self.motion_polygon)
            else:
                self.drawing_poly_points.append((px, py))
            self.motion_polygon(event)
            return

        # 描画開始候補を記録
        self._roi_maybe_start = (event.x, event.y)
        self.roi_action = None

    def drag_roi(self, event: tk.Event) -> None:
        """ドラッグ中：ROI 描画 / 移動 / タイルハイライトを処理する。"""
        # シリーズドラッグ中はタイルハイライトのみ
        if getattr(self.app, "_is_dragging_series", False):
            try:
                idx = self.app._tile_index_at_canvas_coords(event.x, event.y)
                if idx is not None:
                    layout = getattr(self.app, "_last_tile_layout", None)
                    if layout is not None and "canvas_positions" in layout:
                        x0, y0, x1, y1 = layout["canvas_positions"][idx]
                    else:
                        origin = getattr(self.app.canvas, "image_origin", (0, 0))
                        canvas_w = max(1, self.app.canvas.winfo_width())
                        canvas_h = max(1, self.app.canvas.winfo_height())
                        cols = int(self.app.display_cols.get())
                        rows = int(self.app.display_rows.get())
                        grid_w = canvas_w // cols
                        grid_h = canvas_h // rows
                        row = idx // cols
                        col = idx % cols
                        x0 = origin[0] + col * grid_w
                        y0 = origin[1] + row * grid_h
                        x1 = x0 + grid_w - 1
                        y1 = y0 + grid_h - 1
                    if self.app._tile_highlight_rect is not None:
                        self.app.canvas.coords(self.app._tile_highlight_rect, x0, y0, x1, y1)
                    else:
                        self.app._tile_highlight_rect = self.app.canvas.create_rectangle(
                            x0, y0, x1, y1, outline="#ffd60a", width=3, dash=(4,)
                        )
            except Exception:
                pass
            return

        if self.roi_action == "move":
            self._move_roi_to(event.x, event.y)
            return

        # 多角形描画中のドラッグは処理しない（Motionが別途バインドされているため）
        if self.app.roi_shape.get() == "polygon" and self.roi_action == "draw":
            return

        # ドラッグ判定（閾値 4px を超えたら描画開始）
        if self._roi_maybe_start is not None and self.roi_action is None:
            sx, sy = self._roi_maybe_start
            if abs(event.x - sx) > 4 or abs(event.y - sy) > 4:
                self.roi_action = "draw"
                self.roi_start = (sx, sy)
                # 一時描画矩形を作成（破線で表示）
                if self._drawing_rect_id is not None:
                    try:
                        self.app.canvas.delete(self._drawing_rect_id)
                    except Exception:
                        pass
                if self.app.roi_shape.get() == "circle":
                    self._drawing_rect_id = self.app.canvas.create_oval(
                        sx, sy, event.x, event.y, outline=_COLOR_SELECTED, width=2, dash=(4,)
                    )
                else:
                    self._drawing_rect_id = self.app.canvas.create_rectangle(
                        sx, sy, event.x, event.y, outline=_COLOR_SELECTED, width=2, dash=(4,)
                    )
                self._roi_maybe_start = None
                return

        if self.roi_start is None or self._drawing_rect_id is None:
            return
        x0, y0 = self.roi_start
        self.app.canvas.coords(self._drawing_rect_id, x0, y0, event.x, event.y)

    def finish_roi(self, event: tk.Event) -> None:
        """マウスリリース：ROI 確定 / シリーズドロップ / 移動完了を処理する。"""
        # シリーズドロップ処理
        if getattr(self.app, "_is_dragging_series", False) and getattr(self.app, "_dragging_series_uid", None):
            uid = self.app._dragging_series_uid
            cols = int(self.app.display_cols.get())
            rows = int(self.app.display_rows.get())
            idx = self.app._tile_index_at_canvas_coords(event.x, event.y)
            if idx is None:
                origin = getattr(self.app.canvas, "image_origin", (0, 0))
                cx, cy = event.x - origin[0], event.y - origin[1]
                if cx >= 0 and cy >= 0:
                    canvas_w = max(1, self.app.canvas.winfo_width())
                    canvas_h = max(1, self.app.canvas.winfo_height())
                    grid_w = canvas_w // cols
                    grid_h = canvas_h // rows
                    col = min(max(0, int(cx // grid_w)), cols - 1)
                    row = min(max(0, int(cy // grid_h)), rows - 1)
                    idx = row * cols + col
            if idx is not None and 0 <= idx < len(self.app.tile_assignments):
                images = self.app.series.get(uid, [])
                slice_index = 0
                if images:
                    slice_index = min(self.app.slice_var.get(), len(images) - 1)
                self.app.tile_assignments[idx]["series_uid"] = uid
                self.app.tile_assignments[idx]["slice_index"] = slice_index
                self.app.status_var.set(f"Assigned series to tile {idx + 1}")
                self.app.refresh_slice()
            self.app._clear_drag_state()
            return

        # 移動確定
        if self.roi_action == "move":
            self._move_roi_to(event.x, event.y)
            self.update_roi_stats()
            self._update_roi_listbox()
            self.roi_action = None
            self.roi_move_start = None
            self.roi_move_original = None
            return

        # 多角形描画中のリリースの場合は何もしない（ダブルクリックで確定させるため）
        if self.app.roi_shape.get() == "polygon" and self.roi_action == "draw":
            return

        # クリックのみでドラッグ閾値未満だった場合
        if self.roi_start is None:
            self._roi_maybe_start = None
            self.roi_action = None
            return

        # 一時描画矩形を削除
        if self._drawing_rect_id is not None:
            try:
                self.app.canvas.delete(self._drawing_rect_id)
            except Exception:
                pass
            self._drawing_rect_id = None

        # 新しい ROI を確定・追加
        x0, y0 = self._canvas_to_pixel(*self.roi_start)
        x1, y1 = self._canvas_to_pixel(event.x, event.y)
        # サイズが極小の場合は誤クリックとして無視
        if abs(x1 - x0) < 3 and abs(y1 - y0) < 3:
            self.roi_start = None
            self.roi_action = None
            return

        shape = self.app.roi_shape.get()
        rois = self._active_tile_rois()
        label = f"ROI {len(rois) + 1}"
        geom = {"label": label, "shape": shape, "x0": x0, "y0": y0, "x1": x1, "y1": y1}
        try:
            rois.append(geom)
            self.active_roi_index = len(rois) - 1
            self.draw_all_rois()
            self.update_roi_stats()
            self._update_roi_listbox()
        except Exception:
            pass

        self.roi_action = None
        self.roi_start = None

    def motion_polygon(self, event: tk.Event) -> None:
        """多角形描画中のマウス移動（ラバーバンド表示）"""
        if self.roi_action != "draw" or not hasattr(self, "drawing_poly_points") or not self.drawing_poly_points:
            return
            
        # キャンバス座標への変換
        canvas_pts = []
        for px, py in self.drawing_poly_points:
            cx, cy = self._pixel_to_canvas(px, py)
            canvas_pts.extend([cx, cy])
            
        # 現在のマウス位置を追加してラバーバンドにする
        canvas_pts.extend([event.x, event.y])
        
        # 既存の一時オブジェクトをクリア
        if hasattr(self, "_temp_poly_line_id") and self._temp_poly_line_id is not None:
            try:
                self.app.canvas.delete(self._temp_poly_line_id)
            except Exception:
                pass
                
        # 線を描画
        if len(canvas_pts) >= 4:
            self._temp_poly_line_id = self.app.canvas.create_line(
                canvas_pts, fill=_COLOR_SELECTED, width=2, dash=(4,)
            )

    def double_click_roi(self, event: tk.Event) -> None:
        """多角形ROIの描画終了（ダブルクリック）"""
        if self.app.roi_shape.get() != "polygon" or self.roi_action != "draw":
            return
            
        # ダブルクリックイベントが発生した時点で、start_roiが2回走っており点リストの最後に不要な重複がある
        # 3つ以上の異なる点を確保する
        if hasattr(self, "drawing_poly_points") and len(self.drawing_poly_points) >= 3:
            # 重複（最後に追加された点）を取り除く
            self.drawing_poly_points.pop()
            
            # 最低限3点あれば確定
            pts = self.drawing_poly_points
            if len(pts) >= 3:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                
                rois = self._active_tile_rois()
                label = f"ROI {len(rois) + 1}"
                geom = {
                    "label": label,
                    "shape": "polygon",
                    "points": pts,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1
                }
                rois.append(geom)
                self.active_roi_index = len(rois) - 1

        # 状態リセット
        self.roi_action = None
        self.drawing_poly_points = []
        try:
            self.app.canvas.unbind("<Motion>")
        except Exception:
            pass
            
        # 一時表示アイテムの削除
        if hasattr(self, "_temp_poly_line_id") and self._temp_poly_line_id is not None:
            try:
                self.app.canvas.delete(self._temp_poly_line_id)
            except Exception:
                pass
            self._temp_poly_line_id = None
            
        self.draw_all_rois()
        self.update_roi_stats()
        self._update_roi_listbox()

    # ── ROI データの保存・読込・エクスポート ─────────────────────────────────

    def save_roi(self) -> None:
        """選択中の ROI を収集リストに追加する。"""
        geom = self._active_roi_geom()
        if geom is None:
            rois = self._active_tile_rois()
            if not rois:
                messagebox.showinfo("ROI", "保存するROIがありません。画像上でROIを作成してください。")
                return
            # ROIはあるが未選択 → 末尾を自動選択
            self.active_roi_index = len(rois) - 1
            self.draw_all_rois()
        self.update_roi_stats()
        if self.app.last_roi is None:
            messagebox.showinfo("ROI", "ROI統計が取得できませんでした。")
            return
        self.app.collected_rois.append(dict(self.app.last_roi))
        self.app.collection_count_var.set(str(len(self.app.collected_rois)))
        self.app.status_var.set(f"ROI collected: {len(self.app.collected_rois)} items")

    def load_roi(self) -> None:
        """JSON ファイルから ROI データを読み込んでリストに追加する。"""
        path = filedialog.askopenfilename(
            title="ROIを読み込み",
            filetypes=[("ROI files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            shape = str(payload.get("shape", "rectangle"))
            if shape not in {"rectangle", "circle", "polygon"}:
                raise ValueError("ROI shape must be rectangle, circle, or polygon")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            return
        rois = self._active_tile_rois()
        if rois is None:
            messagebox.showwarning("ROI", "タイルが選択されていません。")
            return
        label = f"ROI {len(rois) + 1}"
        geom = {
            "label": label,
            "shape": shape,
            "x0": int(payload["x0"]),
            "y0": int(payload["y0"]),
            "x1": int(payload["x1"]),
            "y1": int(payload["y1"]),
        }
        if shape == "polygon" and "points" in payload:
            geom["points"] = [[int(pt[0]), int(pt[1])] for pt in payload["points"]]
            
        rois.append(geom)
        self.active_roi_index = len(rois) - 1
        self.app.roi_shape.set(shape)
        self.draw_all_rois()
        self.update_roi_stats()
        self._update_roi_listbox()
        self.app.status_var.set(f"ROI loaded: {path}")

    def export_roi_stats(self) -> None:
        """収集したすべての ROI 統計を CSV ファイルに出力する。"""
        rows = list(self.app.collected_rois)
        if not rows:
            messagebox.showinfo("ROI", "エクスポートするROI統計がありません。まずROIを収集してください。")
            return
        path = filedialog.asksaveasfilename(
            title="ROI統計CSVを保存",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile="roi_stats.csv",
        )
        if not path:
            return
        fieldnames = [
            "label",
            "shape",
            "source",
            "series_uid",
            "slice_index",
            "map_kind",
            "x0",
            "y0",
            "x1",
            "y1",
            "count",
            "mean",
            "std",
            "min",
            "max",
        ]
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({key: row.get(key, "") for key in fieldnames})
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))
            return
        self.app.status_var.set(f"ROI stats exported: {path}")

    def clear_collected(self) -> None:
        """収集した ROI 統計をすべて消去する。"""
        if not self.app.collected_rois:
            messagebox.showinfo("ROI", "収集済みのROIはありません。")
            return
        if not messagebox.askyesno("確認", "収集済みのROIをすべて削除しますか？"):
            return
        self.app.collected_rois.clear()
        self.app.collection_count_var.set("0")
        self.app.status_var.set("Collected ROIs cleared")