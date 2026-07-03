from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from PIL import ImageTk

if TYPE_CHECKING:
    from app.gui.desktop import MRIWorkbench


class TileManager:
    """タイルレイアウト・ドラッグ＆ドロップを管理するクラス。

    すべての状態は self.app (MRIWorkbench) 側に保持し、
    このクラスはロジックのみを担う（ROIManager と同じパターン）。
    """

    def __init__(self, app: MRIWorkbench) -> None:
        self.app = app

    # ── レイアウトセレクター ─────────────────────────────────────────────────

    def build_layout_selector(self, parent: ttk.Frame) -> None:
        """3×3 インタラクティブレイアウトセレクターを parent に構築する。"""
        self.app._layout_cells: list[list[tk.Label]] = []
        max_n = 3
        for r in range(max_n):
            row: list[tk.Label] = []
            for c in range(max_n):
                lbl = tk.Label(parent, width=2, height=1, relief="ridge", bg="#f0f0f0")
                lbl.grid(row=r, column=c, padx=0, pady=0)
                lbl.bind("<Enter>",    lambda e, rr=r, cc=c: self.layout_hover(rr, cc))
                lbl.bind("<Leave>",    lambda e: self.update_layout_display())
                lbl.bind("<Button-1>", lambda e, rr=r, cc=c: self.layout_select(rr, cc))
                row.append(lbl)
            self.app._layout_cells.append(row)
        self.update_layout_display()

    def layout_hover(self, r: int, c: int) -> None:
        """ホバー中のセルまでをグリーンでハイライトする。"""
        for i, row in enumerate(self.app._layout_cells):
            for j, lbl in enumerate(row):
                lbl.configure(bg="#32d74b" if (i <= r and j <= c) else "#f0f0f0")

    def update_layout_display(self) -> None:
        """現在の rows×cols 選択をブルーで反映する。"""
        rows = int(self.app.display_rows.get())
        cols = int(self.app.display_cols.get())
        for i, row in enumerate(self.app._layout_cells):
            for j, lbl in enumerate(row):
                lbl.configure(bg="#0078d4" if (i < rows and j < cols) else "#f0f0f0")

    def layout_select(self, r: int, c: int) -> None:
        """レイアウトを (r+1)×(c+1) に切り替えてタイルを再初期化する。"""
        self.app.display_rows.set(r + 1)
        self.app.display_cols.set(c + 1)
        n = (r + 1) * (c + 1)
        default_uid = self.app.current_series_uid or (
            list(self.app.series.keys())[0] if self.app.series else ""
        )
        self.app.tile_assignments = []
        self.app.tile_rois = []
        for i in range(n):
            if i == 0 and default_uid:
                try:
                    imgs = self.app.series.get(default_uid, [])
                    idx_s = min(max(0, self.app.slice_var.get()), len(imgs) - 1) if imgs else 0
                    win, lev = self.app._wl_from_array(imgs[idx_s].pixels) if imgs else ("", "")
                except Exception:
                    win, lev = "", ""
                self.app.tile_assignments.append({
                    "series_uid": default_uid,
                    "slice_index": self.app.slice_var.get(),
                    "window": win,
                    "level": lev,
                    "zoom": 1.0,
                    "pan_x": 0.0,
                    "pan_y": 0.0,
                })
            else:
                self.app.tile_assignments.append({"series_uid": "", "slice_index": 0, "window": "", "level": "", "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0})
            self.app.tile_rois.append([])
        self.app.active_tile = 0
        self.update_layout_display()
        try:
            self.app._sync_ui_to_active_tile()
        except Exception:
            pass
        self.app.refresh_slice()


    # ── タイル操作 ──────────────────────────────────────────────────────────

    def tile_index_at_canvas_coords(self, cx: int, cy: int) -> int | None:
        """キャンバスローカル座標からタイルインデックスを返す。"""
        layout = self.app._last_tile_layout
        if layout is None:
            return None
            
        rows = layout.get("rows", 1)
        cols = layout.get("cols", 1)
        combined_size = layout.get("combined_size", (1, 1))
        origin = layout.get("origin", (0, 0))
        
        ox, oy = origin
        rx = cx - ox
        ry = cy - oy
        
        # リスケール後のグリッド全体サイズ
        scale = self.app.display_scale
        grid_w = combined_size[0] * scale
        grid_h = combined_size[1] * scale
        
        if grid_w <= 0 or grid_h <= 0:
            return None
            
        # グリッドの描画範囲内にあるかチェック
        if 0 <= rx <= grid_w and 0 <= ry <= grid_h:
            cell_w = grid_w / cols
            cell_h = grid_h / rows
            col = min(max(0, int(rx // cell_w)), cols - 1)
            row = min(max(0, int(ry // cell_h)), rows - 1)
            return row * cols + col
            
        return None

    def draw_active_tile_border(self) -> None:
        """アクティブタイルを赤枠でハイライトする。"""
        if self.app._active_tile_rect is not None:
            try:
                self.app.canvas.delete(self.app._active_tile_rect)
            except Exception:
                pass
            self.app._active_tile_rect = None
        if self.app.active_tile is None:
            return
        layout = self.app._last_tile_layout
        if layout is not None and "canvas_positions" in layout:
            pos = layout["canvas_positions"]
            idx = self.app.active_tile
            if 0 <= idx < len(pos):
                x0, y0, x1, y1 = pos[idx]
                try:
                    self.app._active_tile_rect = self.app.canvas.create_rectangle(
                        x0, y0, x1, y1, outline="#ff6b6b", width=3
                    )
                except Exception:
                    self.app._active_tile_rect = None
                return
        # fallback: 均等グリッド
        rows = int(self.app.display_rows.get())
        cols = int(self.app.display_cols.get())
        idx = self.app.active_tile
        if idx < 0 or idx >= rows * cols:
            return
        origin = getattr(self.app.canvas, "image_origin", (0, 0))
        canvas_w = max(1, self.app.canvas.winfo_width())
        canvas_h = max(1, self.app.canvas.winfo_height())
        grid_w = canvas_w // cols
        grid_h = canvas_h // rows
        row = idx // cols
        col = idx % cols
        x0 = origin[0] + col * grid_w
        y0 = origin[1] + row * grid_h
        x1 = x0 + grid_w - 1
        y1 = y0 + grid_h - 1
        try:
            self.app._active_tile_rect = self.app.canvas.create_rectangle(
                x0, y0, x1, y1, outline="#ff6b6b", width=3
            )
        except Exception:
            self.app._active_tile_rect = None

    def configure_tiles(self) -> None:
        """タイルごとにシリーズ・スライスを割り当てるダイアログを開く。"""
        if not self.app.series:
            messagebox.showinfo("Configure Tiles", "読み込まれたシリーズがありません。")
            return
        rows = int(self.app.display_rows.get())
        cols = int(self.app.display_cols.get())
        n = rows * cols
        dlg = tk.Toplevel(self.app)
        dlg.title("Configure Tiles")
        options = [""] + list(self.app.series.keys())
        entries: list[tuple[ttk.Combobox, tk.Spinbox]] = []
        for i in range(n):
            r = i // cols
            c = i % cols
            ttk.Label(dlg, text=f"Tile {i + 1}").grid(row=r * 3, column=c, padx=6, pady=(6, 0))
            cb = ttk.Combobox(dlg, values=options, width=24)
            cb.grid(row=r * 3 + 1, column=c, padx=6)
            sb = tk.Spinbox(dlg, from_=0, to=9999, width=5)
            sb.grid(row=r * 3 + 2, column=c, padx=6, pady=(0, 6))
            if i < len(self.app.tile_assignments):
                cb.set(self.app.tile_assignments[i].get("series_uid", options[0]))
                sb.delete(0, tk.END)
                sb.insert(0, str(self.app.tile_assignments[i].get("slice_index", 0)))
            else:
                cb.set(options[0])
                sb.delete(0, tk.END)
                sb.insert(0, str(self.app.slice_var.get()))
            entries.append((cb, sb))

        def on_ok() -> None:
            new_assigns: list[dict] = []
            new_rois: list = []
            for idx, (cb, sb) in enumerate(entries):
                prev = self.app.tile_assignments[idx] if idx < len(self.app.tile_assignments) else {}
                new_assigns.append({
                    "series_uid": cb.get(),
                    "slice_index": int(sb.get()),
                    "window": prev.get("window", ""),
                    "level": prev.get("level", ""),
                    "zoom": prev.get("zoom", 1.0),
                    "pan_x": prev.get("pan_x", 0.0),
                    "pan_y": prev.get("pan_y", 0.0),
                })
                new_rois.append(self.app.tile_rois[idx] if idx < len(self.app.tile_rois) else [])
            self.app.tile_assignments = new_assigns
            self.app.tile_rois = new_rois
            dlg.destroy()
            try:
                self.app._sync_ui_to_active_tile()
            except Exception:
                pass
            self.app.refresh_slice()

        ttk.Button(dlg, text="OK", command=on_ok).grid(
            row=rows * 3 + 1, column=0, columnspan=cols, pady=8
        )

    # ── ドラッグ＆ドロップ ───────────────────────────────────────────────────

    def cleanup_drag_thumb(self) -> None:
        """ドラッグサムネイル Toplevel を安全に削除する。"""
        if self.app._drag_thumb is not None:
            try:
                self.app._drag_thumb.destroy()
            except Exception:
                pass
            self.app._drag_thumb = None
            self.app._drag_thumb_photo = None

    def create_drag_thumb(self, uid: str, event: tk.Event) -> None:
        """シリーズのサムネイル Toplevel を作成してカーソル近くに表示する。"""
        try:
            images = self.app.series.get(uid)
            if not images:
                return
            idx = self.app.series_last_index.get(uid, min(self.app.slice_var.get(), len(images) - 1))
            pil = self.app._to_display_image(images[idx].pixels)
            thumb = pil.resize((120, 120))
            self.app._drag_thumb_photo = ImageTk.PhotoImage(thumb)
            self.app._drag_thumb = tk.Toplevel(self.app)
            self.app._drag_thumb.wm_overrideredirect(True)
            lbl = tk.Label(self.app._drag_thumb, image=self.app._drag_thumb_photo, borderwidth=1, relief="solid")
            lbl.pack()
            self.app._drag_thumb.attributes("-topmost", True)
            try:
                self.app._drag_thumb.geometry(f"+{event.x_root + 16}+{event.y_root + 16}")
            except Exception:
                try:
                    self.app._drag_thumb.geometry("+9999+9999")
                except Exception:
                    pass
        except Exception:
            self.app._drag_thumb = None
            self.app._drag_thumb_photo = None

    def on_series_drag_start(self, event: tk.Event) -> None:
        """シリーズリストのドラッグ開始を処理する。"""
        widget = event.widget
        self.cleanup_drag_thumb()
        try:
            idx = widget.nearest(event.y)
        except Exception:
            idx = None
        keys = self.app.series_list_uids
        if idx is None or idx < 0 or idx >= len(keys):
            self.app._is_dragging_series = False
            self.app._dragging_series_uid = None
            return
        try:
            bbox = widget.bbox(idx)
            if bbox is None or not (bbox[1] <= event.y <= bbox[1] + bbox[3]):
                self.app._is_dragging_series = False
                self.app._dragging_series_uid = None
                return "break"
        except Exception:
            pass
        uid = keys[idx]
        self.app._dragging_series_uid = uid
        self.app._is_dragging_series = False
        self.create_drag_thumb(uid, event)
        if self.app._tile_highlight_rect is not None:
            try:
                self.app.canvas.delete(self.app._tile_highlight_rect)
            except Exception:
                pass
            self.app._tile_highlight_rect = None

    def on_series_drag_motion(self, event: tk.Event) -> None:
        """ドラッグ中のカーソル移動を処理する。"""
        if not self.app._dragging_series_uid:
            return
        self.app._is_dragging_series = True
        try:
            self.app.series_list.configure(cursor="hand2")
        except Exception:
            pass
        try:
            if self.app._drag_thumb is not None:
                self.app._drag_thumb.geometry(f"+{event.x_root + 16}+{event.y_root + 16}")
        except Exception:
            pass
        # キャンバス上のタイルをハイライト
        try:
            try:
                cx = event.x_root - self.app.canvas.winfo_rootx()
                cy = event.y_root - self.app.canvas.winfo_rooty()
            except Exception:
                cx, cy = event.x, event.y
            idx = self.tile_index_at_canvas_coords(cx, cy)
            if idx is not None:
                layout = self.app._last_tile_layout
                if layout is not None and "canvas_positions" in layout:
                    x0, y0, x1, y1 = layout["canvas_positions"][idx]
                else:
                    rows = int(self.app.display_rows.get())
                    cols = int(self.app.display_cols.get())
                    canvas_w = max(1, self.app.canvas.winfo_width())
                    canvas_h = max(1, self.app.canvas.winfo_height())
                    grid_w = canvas_w // cols
                    grid_h = canvas_h // rows
                    row = idx // cols
                    col = idx % cols
                    origin = getattr(self.app.canvas, "image_origin", (0, 0))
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

    def clear_drag_state(self) -> None:
        """ドラッグ操作に関連する全状態をリセットする。"""
        self.app._is_dragging_series = False
        self.app._dragging_series_uid = None
        try:
            self.app.series_list.configure(cursor="")
        except Exception:
            pass
        if self.app._tile_highlight_rect is not None:
            try:
                self.app.canvas.delete(self.app._tile_highlight_rect)
            except Exception:
                pass
            self.app._tile_highlight_rect = None
        self.cleanup_drag_thumb()

    def on_global_release(self, event: tk.Event) -> None:
        """マウスボタン解放時のドロップ処理を行う。"""
        if not self.app._is_dragging_series or not self.app._dragging_series_uid:
            return
        try:
            x_root, y_root = event.x_root, event.y_root
        except Exception:
            self.clear_drag_state()
            return
        try:
            cx = self.app.canvas.winfo_rootx()
            cy = self.app.canvas.winfo_rooty()
            cw = self.app.canvas.winfo_width()
            ch = self.app.canvas.winfo_height()
        except Exception:
            self.clear_drag_state()
            return
        if not (cx <= x_root <= cx + cw and cy <= y_root <= cy + ch):
            self.clear_drag_state()
            return
        local_x, local_y = x_root - cx, y_root - cy
        idx = self.tile_index_at_canvas_coords(local_x, local_y)
        if idx is None:
            cols = int(self.app.display_cols.get())
            rows = int(self.app.display_rows.get())
            grid_w = max(1, cw) // cols
            grid_h = max(1, ch) // rows
            col = min(max(0, int(local_x // grid_w)), cols - 1)
            row = min(max(0, int(local_y // grid_h)), rows - 1)
            idx = row * cols + col
        if 0 <= idx < len(self.app.tile_assignments):
            uid = self.app._dragging_series_uid
            images = self.app.series.get(uid, [])
            slice_index = min(self.app.slice_var.get(), len(images) - 1) if images else 0
            self.app.tile_assignments[idx]["series_uid"] = uid
            self.app.tile_assignments[idx]["slice_index"] = slice_index
            while idx >= len(self.app.tile_rois):
                self.app.tile_rois.append([])
            win, lev = self.app._wl_from_array(images[slice_index].pixels) if images else ("", "")
            self.app.tile_assignments[idx]["window"] = win
            self.app.tile_assignments[idx]["level"] = lev
            self.app.status_var.set(f"Assigned series to tile {idx + 1}")
            self.app.refresh_slice()
        self.clear_drag_state()
