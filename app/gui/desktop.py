from __future__ import annotations

import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from app.gui.roi_manager import ROIManager
from app.gui.tile_manager import TileManager
from app.gui.web_server import LocalWebServer
import webbrowser
import struct
import gzip

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.dicom import DicomImage, load_dicom_folder
from app.core.maps import build_measurement_stack, compute_adc_map, compute_t1_ir_map, compute_t2_map


class MRIWorkbench(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MRI Workbench")
        self.geometry("1220x780")
        self.minsize(980, 640)
        self.state("zoomed")

        # ── データ状態 ──────────────────────────────────────────────────────────
        self.series: dict[str, list[DicomImage]] = {}
        self._volume_cache: dict[str, tuple[np.ndarray, float, float, float]] = {}
        self.current_series_uid: str | None = None
        self.current_image: np.ndarray | None = None
        self.current_map: np.ndarray | None = None
        self.current_source = "slice"
        self.current_photo: ImageTk.PhotoImage | None = None
        self.settings_path = Path.home() / ".mri_workbench_settings.json"

        # ── 表示スケール・タイル ────────────────────────────────────────────────
        self.display_scale = 1.0
        self.zoom_factor = 1.0
        self.display_rows = tk.IntVar(value=2)
        self.display_cols = tk.IntVar(value=3)
        self.tile_assignments: list[dict[str, object]] = []
        self.tile_rois: list[list[dict]] = []  # タイルごとの ROI リスト
        self.active_tile: int | None = 0
        self._tile_highlight_rect: int | None = None
        self._last_tile_layout: dict | None = None
        self._active_tile_rect: int | None = None

        # ── ROI 状態（タイル横断的なもののみ app 側に保持）──────────────────────
        # ROI 固有の内部状態（roi_start, roi_action 等）は ROIManager 側に保持
        self.last_roi: dict[str, object] | None = None
        self.collected_rois: list[dict[str, object]] = []
        self.collection_count_var = tk.StringVar(value="0")

        # ── ドラッグ＆ドロップ状態 ──────────────────────────────────────────────
        self._dragging_series_uid: str | None = None
        self._is_dragging_series = False
        self._drag_thumb: tk.Toplevel | None = None
        self._drag_thumb_photo: ImageTk.PhotoImage | None = None
        self.series_list_uids: list[str] = []
        self.series_last_index: dict[str, int] = {}

        # ── WW/WL 右ドラッグ状態 ────────────────────────────────────────────
        self._wl_drag_start: tuple[int, int] | None = None
        self._wl_drag_start_wl: tuple[float, float] | None = None

        # ── 画像移動（Pan）状態 ──────────────────────────────────────────────
        self._pan_start: tuple[int, int] | None = None
        self._pan_start_val: tuple[float, float] | None = None

        # ── UI 制御 ─────────────────────────────────────────────────────────────
        self.wheel_action = tk.StringVar(value="slice")
        self.roi = ROIManager(self)
        self.tiles = TileManager(self)
        self.web_server = LocalWebServer()

        self._build_ui()

        # 設定・イベント登録（UI構築後）
        self._load_settings()
        self._ensure_offline_assets()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        n = int(self.display_rows.get()) * int(self.display_cols.get())
        if not self.tile_assignments:
            self.tile_assignments = [
                {"series_uid": "", "slice_index": 0, "window": "", "level": "", "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
                for _ in range(n)
            ]
            self.tile_rois = [[] for _ in range(n)]

    def _build_ui(self) -> None:
        """UIを組み立てるオーケストレーター。"""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_ribbon()
        content = ttk.PanedWindow(self, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew")
        self._build_left_panel(content)
        self._build_canvas_panel(content)
        self._build_right_panel(content)

    def _build_ribbon(self) -> None:
        """リボンバー（File / Maps / WL / Zoom / ROI グループ）を構築する。"""
        ribbon = ttk.Frame(self, padding=(10, 8))
        ribbon.grid(row=0, column=0, sticky="ew")

        # File & DICOM Path グループ
        file_group = ttk.LabelFrame(ribbon, text="File & DICOM Path", padding=8)
        file_group.grid(row=0, column=0, sticky="nsw", padx=(0, 8))
        ttk.Button(file_group, text="Open folder", command=self.choose_folder).grid(row=0, column=0, sticky="ew")
        ttk.Button(file_group, text="Open NIfTI",  command=self.choose_nifti).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ttk.Button(file_group, text="Load DICOM",  command=self.load_series).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        
        # Save & Export Buttons at Row 2
        ttk.Button(file_group, text="Save Image",  command=self.save_active_slice_image).grid(row=2, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(file_group, text="Export NIfTI", command=self.export_series_as_nifti).grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=(4, 0))
        
        path_frame = ttk.Frame(file_group)
        path_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        path_frame.columnconfigure(0, weight=1)
        self.folder_var = tk.StringVar()
        ttk.Entry(path_frame, textvariable=self.folder_var, width=28).grid(row=0, column=0, sticky="ew")

        # Maps / Layout グループ
        map_group = ttk.LabelFrame(ribbon, text="Maps / Layout", padding=8)
        map_group.grid(row=0, column=1, sticky="nsw", padx=(0, 8))
        self.map_kind = tk.StringVar(value="t1")
        
        # 1行目: マップ計算関係
        ttk.Label(map_group, text="Type:").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(map_group, text="T1",  value="t1",  variable=self.map_kind).grid(row=0, column=1, sticky="w", padx=(4, 0))
        ttk.Radiobutton(map_group, text="T2",  value="t2",  variable=self.map_kind).grid(row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Radiobutton(map_group, text="ADC", value="adc", variable=self.map_kind).grid(row=0, column=3, sticky="w", padx=(6, 0))
        ttk.Button(map_group, text="Calculate", command=self.calculate_map).grid(row=0, column=4, sticky="ew", padx=(10, 0))
        
        # 2行目: タイル・レイアウト関係
        layout_sub = ttk.Frame(map_group)
        layout_sub.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        ttk.Label(layout_sub, text="Tiles:").grid(row=0, column=0, sticky="w")
        layout_frame = ttk.Frame(layout_sub)
        layout_frame.grid(row=0, column=1, sticky="w", padx=(4, 0))
        self.tiles.build_layout_selector(layout_frame)
        ttk.Button(layout_sub, text="Configure", command=self.tiles.configure_tiles).grid(row=0, column=2, padx=(8, 0))
        ttk.Button(layout_sub, text="MPR View", command=self.enable_mpr_view).grid(row=0, column=3, padx=(4, 0))

        # Window / Level グループ
        wl_group = ttk.LabelFrame(ribbon, text="Window / Level", padding=8)
        wl_group.grid(row=0, column=2, sticky="nse", padx=(0, 0))
        self.window_var = tk.StringVar(value="")
        self.level_var = tk.StringVar(value="")
        ttk.Label(wl_group, text="W").grid(row=0, column=0, sticky="w")
        ttk.Entry(wl_group, textvariable=self.window_var, width=8).grid(row=0, column=1, padx=(4, 8))
        ttk.Label(wl_group, text="L").grid(row=0, column=2, sticky="w")
        ttk.Entry(wl_group, textvariable=self.level_var, width=8).grid(row=0, column=3, padx=(4, 8))
        ttk.Button(wl_group, text="Apply", command=self._apply_wl_and_redraw).grid(row=0, column=4)
        self.window_scale = ttk.Scale(wl_group, orient="horizontal", command=lambda v: self._on_wl_scale_change("w", v))
        self.window_scale.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.level_scale = ttk.Scale(wl_group, orient="horizontal", command=lambda v: self._on_wl_scale_change("l", v))
        self.level_scale.grid(row=1, column=2, columnspan=2, sticky="ew", pady=(6, 0))

        # Zoom & Wheel グループ
        zoom_group = ttk.LabelFrame(ribbon, text="Zoom & Wheel", padding=8)
        zoom_group.grid(row=0, column=3, sticky="nsw", padx=(8, 0))
        self.zoom_label = tk.StringVar(value="100%")
        ttk.Button(zoom_group, text="+",    width=3, command=self._zoom_in).grid(row=0, column=0)
        ttk.Button(zoom_group, text="-",    width=3, command=self._zoom_out).grid(row=0, column=1, padx=(6, 0))
        ttk.Button(zoom_group, text="Reset",         command=self._reset_zoom).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(zoom_group, textvariable=self.zoom_label).grid(row=1, column=0, columnspan=3, pady=(4, 0))
        ttk.Radiobutton(zoom_group, text="Wheel: Slice", value="slice", variable=self.wheel_action).grid(row=2, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Radiobutton(zoom_group, text="Wheel: Zoom",  value="zoom",  variable=self.wheel_action).grid(row=3, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # ROI グループ
        roi_group = ttk.LabelFrame(ribbon, text="ROI", padding=8)
        roi_group.grid(row=0, column=4, sticky="nse", padx=(8, 0))
        self.roi_shape = tk.StringVar(value="circle")
        
        # 1行目: 形状の選択
        ttk.Radiobutton(roi_group, text="Rectangle", value="rectangle", variable=self.roi_shape).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(roi_group, text="Circle",    value="circle",    variable=self.roi_shape).grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Radiobutton(roi_group, text="Polygon",   value="polygon",   variable=self.roi_shape).grid(row=0, column=2, sticky="w", padx=(8, 0))
        
        # デフォルト形状設定用のコンボボックス
        ttk.Label(roi_group, text="Default:").grid(row=0, column=3, sticky="w", padx=(12, 0))
        self.default_shape_cb = ttk.Combobox(roi_group, values=["rectangle", "circle", "polygon"], state="readonly", width=10)
        self.default_shape_cb.grid(row=0, column=4, sticky="w", padx=(4, 0))
        self.default_shape_cb.bind("<<ComboboxSelected>>", self._on_default_shape_changed)
        
        # 2行目: 各種アクション
        actions_frame = ttk.Frame(roi_group)
        actions_frame.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        ttk.Button(actions_frame, text="Curved MPR",     command=self.generate_curved_mpr).grid(row=0, column=0, padx=(0, 4))
        ttk.Button(actions_frame, text="Collect ROI",    command=self.roi.save_roi).grid(row=0, column=1, padx=(0, 4))
        ttk.Button(actions_frame, text="Load ROI",       command=self.roi.load_roi).grid(row=0, column=2, padx=(0, 4))
        ttk.Button(actions_frame, text="Delete ROI",     command=self.roi.delete_selected_roi).grid(row=0, column=3, padx=(0, 4))
        ttk.Button(actions_frame, text="Export All",     command=self.roi.export_roi_stats).grid(row=0, column=4, padx=(0, 4))
        ttk.Button(actions_frame, text="Clear Collected",command=self.roi.clear_collected).grid(row=0, column=5, padx=(0, 4))
        ttk.Label(actions_frame, textvariable=self.collection_count_var).grid(row=0, column=6, padx=(4, 0))

        # 3D グループ
        three_d_group = ttk.LabelFrame(ribbon, text="3D", padding=8)
        three_d_group.grid(row=0, column=5, sticky="nse", padx=(8, 0))
        ttk.Button(three_d_group, text="3D View", command=self.show_3d_view).grid(row=0, column=0)

    def _build_left_panel(self, content: ttk.PanedWindow) -> None:
        """左パネル（シリーズリスト・スライスバー）を構築する。"""
        left = ttk.Frame(content, padding=10)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        content.add(left, weight=0)

        ttk.Label(left, text="Series  (Ctrl/Shiftで複数選択)").grid(row=0, column=0, sticky="w")
        
        # リストボックスとスクロールバーを囲むフレーム
        list_frame = ttk.Frame(left)
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(4, 12))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        
        self.series_list = tk.Listbox(
            list_frame, height=18, width=34, exportselection=False,
            selectmode=tk.EXTENDED,
        )
        self.series_list.grid(row=0, column=0, sticky="nsew")
        
        # 縦スクロールバー
        v_scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.series_list.yview)
        v_scroll.grid(row=0, column=1, sticky="ns")
        self.series_list.configure(yscrollcommand=v_scroll.set)
        
        # 横スクロールバー
        h_scroll = ttk.Scrollbar(list_frame, orient="horizontal", command=self.series_list.xview)
        h_scroll.grid(row=1, column=0, sticky="ew")
        self.series_list.configure(xscrollcommand=h_scroll.set)

        self.series_list.bind("<<ListboxSelect>>", self.on_series_select)
        self.series_list.bind("<ButtonPress-1>", self.tiles.on_series_drag_start)
        self.series_list.bind("<B1-Motion>", self.tiles.on_series_drag_motion)

        # Delete Selected Series ボタンを追加 (row=2)
        self.btn_delete_series = ttk.Button(left, text="Delete Selected Series", command=self.delete_selected_series)
        self.btn_delete_series.grid(row=2, column=0, sticky="ew", pady=(0, 12))

        ttk.Label(left, text="Slice").grid(row=3, column=0, sticky="w")
        self.slice_var = tk.IntVar(value=0)
        self.slice_scale = ttk.Scale(left, from_=0, to=0, orient="horizontal", command=self.on_slice_change)
        self.slice_scale.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.slice_label = ttk.Label(left, text="0 / 0")
        self.slice_label.grid(row=5, column=0, sticky="w", pady=(4, 0))

    def _build_canvas_panel(self, content: ttk.PanedWindow) -> None:
        """メインキャンバスエリア（画像表示・ステータスバー）を構築する。"""
        main = ttk.Frame(content, padding=(0, 10))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        content.add(main, weight=1)

        self.canvas = tk.Canvas(main, bg="#14161a", highlightthickness=0, takefocus=True)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>",   self.roi.start_roi)
        self.canvas.bind("<B1-Motion>",       self.roi.drag_roi)
        self.canvas.bind("<ButtonRelease-1>", self.roi.finish_roi)
        self.canvas.bind("<Double-Button-1>", self.roi.double_click_roi)
        self.canvas.bind("<Configure>",       lambda e: self.redraw_current())
        self.canvas.bind("<MouseWheel>",      self.on_mouse_wheel)
        self.canvas.bind("<Button-4>",        self.on_mouse_wheel)
        self.canvas.bind("<Button-5>",        self.on_mouse_wheel)
        self.canvas.bind("<Delete>",          lambda e: self.roi.delete_selected_roi())
        # 右ドラッグで WW/WL 調整
        self.canvas.bind("<ButtonPress-3>",   self._on_wl_drag_start)
        self.canvas.bind("<B3-Motion>",       self._on_wl_drag_motion)
        self.canvas.bind("<ButtonRelease-3>", lambda e: setattr(self, "_wl_drag_start", None))
        # 中ボタンまたは Shift+左ボタンで画像をスクロール（Pan）
        self.canvas.bind("<ButtonPress-2>",   self._on_pan_start)
        self.canvas.bind("<B2-Motion>",       self._on_pan_motion)
        self.canvas.bind("<ButtonRelease-2>", lambda e: setattr(self, "_pan_start", None))
        self.canvas.bind("<Shift-ButtonPress-1>",   self._on_pan_start)
        self.canvas.bind("<Shift-B1-Motion>",       self._on_pan_motion)
        self.canvas.bind("<Shift-ButtonRelease-1>", lambda e: setattr(self, "_pan_start", None))
        self.bind_all("<ButtonRelease-1>", self.tiles.on_global_release)

        self.status_var = tk.StringVar(value="DICOMフォルダを選んでください")
        ttk.Label(main, textvariable=self.status_var).grid(row=1, column=0, sticky="ew", pady=(8, 0))

    def _build_right_panel(self, content: ttk.PanedWindow) -> None:
        """右パネル（メタデータ・ROI統計テキスト・ROIリスト）を構築する。"""
        right = ttk.Frame(content, padding=10)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)
        content.add(right, weight=0)

        ttk.Label(right, text="Image information").grid(row=0, column=0, sticky="w")
        self.meta_text = tk.Text(right, height=14, width=38, wrap="word")
        self.meta_text.grid(row=1, column=0, sticky="nsew", pady=(4, 8))
        self.meta_text.configure(state="disabled")

        ttk.Label(right, text="ROI").grid(row=2, column=0, sticky="w")
        self.roi_text = tk.StringVar(value="画像上でドラッグするとROI統計を表示します")
        ttk.Label(right, textvariable=self.roi_text, wraplength=280).grid(row=3, column=0, sticky="ew", pady=(4, 0))

        # ROI リストボックス（全ROIを一覧表示・クリックで選択）
        self.roi_listbox = tk.Listbox(
            right, height=8, width=38, exportselection=False, font=("Courier", 9)
        )
        self.roi_listbox.grid(row=4, column=0, sticky="nsew", pady=(6, 0))
        self.roi_listbox.bind("<<ListboxSelect>>", self.roi.select_roi_by_listbox)


    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="DICOMフォルダを選択")
        if folder:
            self.folder_var.set(folder)

    def choose_nifti(self) -> None:
        """NIfTIファイル (.nii, .nii.gz) を選択してロードし、モックDICOMシリーズとして登録する。"""
        file_path = filedialog.askopenfilename(
            title="NIfTIファイルを開く",
            filetypes=[("NIfTI files", "*.nii *.nii.gz"), ("All files", "*.*")]
        )
        if not file_path:
            return
            
        self.status_var.set(f"NIfTIファイルを読み込み中: {file_path}")
        self.update_idletasks()
        
        try:
            self._volume_cache.clear()
            series_uid, imgs = self._load_nifti_as_dicom_series(file_path)
            
            # 既存のシリーズ一覧に追加または上書き
            self.series[series_uid] = imgs
            
            # UIのリストボックス更新
            self.series_list.delete(0, tk.END)
            self.series_list_uids = []
            for uid, images in self.series.items():
                first = images[0]
                label = f"{first.series_description}  ({len(images)} images)"
                self.series_list.insert(tk.END, label)
                self.series_list.itemconfig(tk.END, foreground="#111111")
                self.series_list_uids.append(uid)
                
            # ロードしたNIfTIシリーズを選択
            sel_idx = self.series_list_uids.index(series_uid)
            self.series_list.selection_clear(0, tk.END)
            self.series_list.selection_set(sel_idx)
            self.on_series_select()
            self.refresh_slice()
            
            # アクティブなタイルに割り当て
            tile_idx = self.active_tile if self.active_tile is not None else 0
            if 0 <= tile_idx < len(self.tile_assignments):
                self.tile_assignments[tile_idx]["series_uid"] = series_uid
                
            # WW/WLの初期値設定
            try:
                win, lev = self._wl_from_array(imgs[0].pixels)
                self.tile_assignments[tile_idx]["window"] = win
                self.tile_assignments[tile_idx]["level"] = lev
                self._sync_ui_to_active_tile()
            except Exception:
                pass
                
            self.redraw_current()
            
            self.status_var.set(f"NIfTIファイルが読み込まれました: {series_uid} ({len(imgs)} slices)")
            messagebox.showinfo("NIfTI Load", f"NIfTIシリーズ '{series_uid}' を読み込みました。\nスライス数: {len(imgs)}")
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            messagebox.showerror("NIfTI Load Error", f"NIfTIファイルの読み込みに失敗しました:\n{e}")
            self.status_var.set("NIfTI読み込みエラー")

    def _load_nifti_as_dicom_series(self, path_str: str) -> tuple[str, list[DicomImage]]:
        import gzip
        path = Path(path_str)
        filename = path.name
        
        # Open file (gzip or standard)
        if path.suffix == ".gz" or (len(path.suffixes) > 1 and path.suffixes[-2] == ".nii"):
            f = gzip.open(path, "rb")
        else:
            f = open(path, "rb")
            
        try:
            header_bytes = f.read(348)
            if len(header_bytes) < 348:
                raise ValueError("Header is too short")
                
            # Parse dim[8] (offset 40, int16[8])
            dims = struct.unpack("<" + "h" * 8, header_bytes[40:56])
            num_dims = dims[0]
            if num_dims < 3:
                raise ValueError(f"Unsupported NIfTI dimension count: {num_dims}")
                
            w, h, d = dims[1], dims[2], dims[3]
            
            # Parse datatype (offset 70, int16)
            datatype = struct.unpack("<h", header_bytes[70:72])[0]
            
            # Parse pixdim[8] (offset 76, float32[8])
            pixdims = struct.unpack("<" + "f" * 8, header_bytes[76:108])
            spacing_x = float(pixdims[1])
            spacing_y = float(pixdims[2])
            spacing_z = float(pixdims[3])
            
            # Parse vox_offset (offset 108, float32)
            vox_offset = struct.unpack("<f", header_bytes[108:112])[0]
            
            # Parse cal_min (offset 120, float32) and cal_max (offset 124, float32)
            cal_min, cal_max = struct.unpack("<ff", header_bytes[120:128])
            nii_win, nii_lev = None, None
            if cal_max > cal_min:
                nii_win = cal_max - cal_min
                nii_lev = (cal_max + cal_min) / 2.0
            
            # Read voxels
            f.seek(int(vox_offset))
            voxel_bytes = f.read()
            
            dtype_map = {
                2: np.uint8,
                4: np.int16,
                8: np.int32,
                16: np.float32,
                64: np.float64,
                512: np.uint16,
                768: np.uint32,
            }
            if datatype not in dtype_map:
                raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")
                
            dtype = dtype_map[datatype]
            
            # Create array
            arr = np.frombuffer(voxel_bytes, dtype=dtype)
            arr = arr.reshape((w, h, d), order='F')
            
        finally:
            f.close()
            
        # Build list of DicomImage slices
        imgs = []
        for z in range(d):
            slice_2d = arr[:, :, z]
            # Transpose to match DICOM rows (Y) and columns (X)
            pixels = slice_2d.T.astype(np.float32)
            # Flip Y (NIfTI Y starts from bottom)
            pixels = np.flipud(pixels)
            
            # Construct mock DicomImage
            img = DicomImage(
                path=path,
                series_uid=filename,
                series_description=f"NIfTI: {filename}",
                instance_number=z + 1,
                rows=h,
                columns=w,
                echo_time=None,
                inversion_time=None,
                b_value=None,
                position=(0.0, 0.0, float(z) * spacing_z),
                pixels=pixels,
                metadata={
                    "transfer_syntax": "NIfTI",
                    "sop_instance_uid": f"{filename}-slice-{z}",
                    "rescale_slope": 1.0,
                    "rescale_intercept": 0.0,
                    "pixel_spacing": [spacing_y, spacing_x],
                    "slice_spacing": spacing_z,
                    "window": nii_win,
                    "level": nii_lev,
                }
            )
            imgs.append(img)
            
        return filename, imgs

    def load_series(self) -> None:
        folder = Path(self.folder_var.get()).expanduser()
        try:
            self._volume_cache.clear()
            self.series = load_dicom_folder(folder)
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            return

        self.series_list.delete(0, tk.END)
        self.series_list_uids = []
        for uid, images in self.series.items():
            first = images[0]
            label = f"{first.series_description}  ({len(images)} images)"
            self.series_list.insert(tk.END, label)
            self.series_list.itemconfig(tk.END, foreground="#111111")
            self.series_list_uids.append(uid)
        self.series_list.selection_set(0)
        self.on_series_select()
        self.status_var.set(f"{len(self.series)} series loaded")
        # when series loaded, if first tile empty, set it to current series
        if self.tile_assignments:
            if self.tile_assignments[0].get("series_uid") == "":
                self.tile_assignments[0]["series_uid"] = self.current_series_uid or ""
                # initialize per-tile WW/WL for first tile from the assigned image
                try:
                    uid = self.current_series_uid
                    imgs = self.series.get(uid, []) if uid else []
                    if imgs:
                        idx = min(self.slice_var.get(), len(imgs) - 1)
                        meta = imgs[idx].metadata or {}
                        if meta.get("window") is not None and meta.get("level") is not None:
                            win = str(meta.get("window"))
                            lev = str(meta.get("level"))
                        else:
                            win, lev = self._wl_from_array(imgs[idx].pixels)
                        self.tile_assignments[0]["window"] = win
                        self.tile_assignments[0]["level"] = lev
                except Exception:
                    pass

    def on_series_select(self, _event: object | None = None) -> None:
        """シリーズリストの選択イベント。単一選択時は従来通り、複数選択時は自動レイアウト。"""
        if getattr(self, "_is_dragging_series", False):
            return
        selection = self.series_list.curselection()
        if not selection:
            return

        # 選択された全 UID を収集
        uids: list[str] = []
        for sel_idx in selection:
            try:
                uids.append(self.series_list_uids[sel_idx])
            except IndexError:
                pass
        if not uids:
            return

        # プライマリシリーズ（先頭）を設定
        primary_uid = uids[0]
        self.current_series_uid = primary_uid
        image_count = len(self.series[primary_uid])
        self.slice_scale.configure(to=max(0, image_count - 1))
        last = self.series_last_index.get(primary_uid, None)
        if last is None:
            last = min(self.slice_var.get(), max(0, image_count - 1))
        self.slice_var.set(last)
        try:
            self.slice_scale.set(last)
        except Exception:
            pass

        if len(uids) >= 2:
            # 複数選択：自動レイアウトで各タイルに割り当て
            rows, cols = self._optimal_layout(len(uids))
            self._apply_auto_layout(uids, rows, cols)
        else:
            # 単一選択
            tile_idx = self.active_tile if self.active_tile is not None else 0
            if 0 <= tile_idx < len(self.tile_assignments):
                self.tile_assignments[tile_idx]["series_uid"] = primary_uid
                imgs = self.series.get(primary_uid, [])
                si = min(last, len(imgs) - 1) if imgs else 0
                self.tile_assignments[tile_idx]["slice_index"] = si
                # W/L も初期化
                meta = imgs[si].metadata or {} if imgs else {}
                if meta.get("window") is not None and meta.get("level") is not None:
                    win = str(meta.get("window"))
                    lev = str(meta.get("level"))
                else:
                    win, lev = self._wl_from_array(imgs[si].pixels) if imgs else ("", "")
                self.tile_assignments[tile_idx]["window"] = win
                self.tile_assignments[tile_idx]["level"] = lev
            self.refresh_slice()
            self._sync_ui_to_active_tile()

    def on_slice_change(self, value: str) -> None:
        new_index = int(float(value))
        self.slice_var.set(new_index)
        # アクティブタイルのスライスインデックスを更新
        tile_idx = self.active_tile
        if tile_idx is not None and 0 <= tile_idx < len(self.tile_assignments):
            self.tile_assignments[tile_idx]["slice_index"] = new_index
        self.refresh_slice()

    def refresh_slice(self) -> None:
        if not self.current_series_uid:
            return
            
        idx = self.active_tile
        assign = self.tile_assignments[idx] if (idx is not None and idx < len(self.tile_assignments)) else {}
        view_plane = assign.get("view_plane", "axial")
        index = int(assign.get("slice_index", self.slice_var.get()))
        
        uid = self.current_series_uid
        images = self.series[uid]
        max_idx = self._get_assignment_slice_count(assign) if idx is not None else len(images)
        index = min(max(0, index), max(0, max_idx - 1))
        
        # 1. 断面によるスライス切り出し
        if view_plane == "axial":
            image = images[index]
            self.current_image = image.pixels
            self.show_metadata(image)
        else:
            vol_info = self.get_series_volume(uid)
            if vol_info:
                vol, dx, dy, dz = vol_info
                D, H, W = vol.shape
                if view_plane == "sagittal":
                    x_idx = min(max(0, index), W - 1)
                    slice_raw = vol[:, :, x_idx]
                    img_pil = Image.fromarray(slice_raw)
                    new_h = int(round(D * dz / dy))
                    img_pil = img_pil.resize((H, new_h), Image.Resampling.BILINEAR)
                    self.current_image = np.flipud(np.array(img_pil))
                else: # coronal
                    y_idx = min(max(0, index), H - 1)
                    slice_raw = vol[:, y_idx, :]
                    img_pil = Image.fromarray(slice_raw)
                    new_h = int(round(D * dz / dx))
                    img_pil = img_pil.resize((W, new_h), Image.Resampling.BILINEAR)
                    self.current_image = np.flipud(np.array(img_pil))
            else:
                self.current_image = images[0].pixels
            self.show_metadata(images[0])
            
        self.current_map = None
        self.current_source = "slice"
        self.slice_label.configure(text=f"{index + 1} / {max_idx}")
        
        # 最終インデックス記憶
        try:
            self.series_last_index[self.current_series_uid] = index
        except Exception:
            pass
            
        # WLスライダー範囲設定と描画
        if self.current_image is not None:
            try:
                self._update_wl_scales(self.current_image)
            except Exception:
                pass
            self.show_array(self.current_image)

    def redraw_current(self) -> None:
        if self.current_source == "map" and self.current_map is not None:
            self.show_array(self.current_map)
        elif self.current_image is not None:
            self.show_array(self.current_image)

    def calculate_map(self) -> None:
        if not self.current_series_uid:
            return
        images = self.series[self.current_series_uid]
        kind = self.map_kind.get()
        try:
            values, stack = self._measurement_stack(images, kind, self.slice_var.get())
            if kind == "t1":
                result = compute_t1_ir_map(values, stack)
            elif kind == "t2":
                result = compute_t2_map(values, stack)
            else:
                result = compute_adc_map(values, stack)
        except Exception as exc:
            messagebox.showerror("Map error", str(exc))
            return
        self.current_map = result
        self.current_source = "map"
        self.show_array(result)
        finite = result[np.isfinite(result)]
        unit = "ms" if kind in {"t1", "t2"} else "mm2/s"
        if finite.size:
            self.status_var.set(f"{kind.upper()} map: mean {np.mean(finite):.5g} {unit}")
        else:
            self.status_var.set(f"{kind.upper()} map calculated, but no valid pixels")

    def _measurement_stack(self, images: list[DicomImage], kind: str, slice_index: int) -> tuple[list[float], np.ndarray]:
        """maps.build_measurement_stack への薄いラッパー（後方互換のために残す）。"""
        return build_measurement_stack(images, kind, slice_index)

    def _compose_tile_grid(self, array: np.ndarray) -> Image.Image:
        """タイルレイアウト用の合成 PIL Image を作成して返す。失敗時は単画像にフォールバック。"""
        rows = int(self.display_rows.get())
        cols = int(self.display_cols.get())
        try:
            tile_images: list[Image.Image] = []
            tile_arrays: list[np.ndarray] = []
            for i in range(rows * cols):
                zoom_val = 1.0
                pan_x = 0.0
                pan_y = 0.0
                if i < len(self.tile_assignments):
                    assign = self.tile_assignments[i]
                    zoom_val = float(assign.get("zoom", 1.0))
                    pan_x = float(assign.get("pan_x", 0.0))
                    pan_y = float(assign.get("pan_y", 0.0))
                    series_uid = assign.get("series_uid")
                    slice_idx = int(assign.get("slice_index", 0))
                    view_plane = assign.get("view_plane", "axial")
                    imgs = self.series.get(series_uid) if series_uid in self.series else None
                    if imgs:
                        if view_plane == "axial":
                            arr = imgs[min(max(0, slice_idx), len(imgs) - 1)].pixels
                        else:
                            vol_info = self.get_series_volume(series_uid)
                            if vol_info:
                                vol, dx, dy, dz = vol_info
                                D, H, W = vol.shape
                                if view_plane == "sagittal":
                                    x_idx = min(max(0, slice_idx), W - 1)
                                    slice_raw = vol[:, :, x_idx]
                                    img_pil = Image.fromarray(slice_raw)
                                    new_h = int(round(D * dz / dy))
                                    img_pil = img_pil.resize((H, new_h), Image.Resampling.BILINEAR)
                                    arr = np.flipud(np.array(img_pil))
                                else: # coronal
                                    y_idx = min(max(0, slice_idx), H - 1)
                                    slice_raw = vol[:, y_idx, :]
                                    img_pil = Image.fromarray(slice_raw)
                                    new_h = int(round(D * dz / dx))
                                    img_pil = img_pil.resize((W, new_h), Image.Resampling.BILINEAR)
                                    arr = np.flipud(np.array(img_pil))
                            else:
                                arr = imgs[0].pixels
                                
                        win = assign.get("window", "")
                        lev = assign.get("level", "")
                        tile_arrays.append(arr)
                        img = self._to_display_image(arr, window=win, level=lev)
                        tile_images.append(self._zoom_image(img, zoom_val, pan_x, pan_y))
                        continue
                # フォールバック：黒タイル
                empty = np.zeros_like(array)
                tile_arrays.append(empty)
                img = self._to_display_image(empty)
                tile_images.append(self._zoom_image(img, zoom_val, pan_x, pan_y))

            # 全タイルのピクセルを使って WL スライダー範囲を更新
            try:
                if tile_arrays:
                    all_pixels = np.concatenate([a.ravel() for a in tile_arrays])
                    self._update_wl_scales(all_pixels)
            except Exception:
                pass

            # グリッドサイズを計算
            spacing = 5
            widths = [max(img.width for img in tile_images[j::cols]) for j in range(cols)]
            heights = [
                max(tile_images[i * cols:(i + 1) * cols], key=lambda im: im.height).height
                for i in range(rows)
            ]
            total_w = sum(widths) + spacing * (cols - 1)
            total_h = sum(heights) + spacing * (rows - 1)
            grid = Image.new("L", (total_w, total_h))
            positions: list[tuple[int, int, int, int]] = []
            tile_origins: list[tuple[int, int]] = []   # タイル画像の合成画像内原点
            y = 0
            idx = 0
            for r in range(rows):
                x = 0
                row_h = heights[r]
                for c in range(cols):
                    img = tile_images[idx]
                    paste_y = y + (row_h - img.height) // 2
                    grid.paste(img, (x, paste_y))
                    positions.append((x, y, x + widths[c] - 1, y + row_h - 1))
                    tile_origins.append((x, paste_y))  # 実際に画像が貼られた原点
                    x += widths[c] + spacing
                    idx += 1
                y += row_h + spacing
            self._last_tile_layout = {
                "rows": rows,
                "cols": cols,
                "positions": positions,
                "tile_origins": tile_origins,
                "spacing": spacing,
                "combined_size": (total_w, total_h),
            }

            return grid
        except Exception:
            return self._to_display_image(array)

    def _zoom_image(self, img: Image.Image, zoom: float, pan_x: float = 0.0, pan_y: float = 0.0) -> Image.Image:
        """画像を zoom 倍に拡大/縮小し、pan_x/pan_y（元画像ピクセル）分シフトして、元のサイズに合わせてクロップまたはパディングして配置する。"""
        if abs(zoom - 1.0) < 1e-4 and abs(pan_x) < 1e-4 and abs(pan_y) < 1e-4:
            return img
        w, h = img.width, img.height
        new_w = max(1, int(round(w * zoom)))
        new_h = max(1, int(round(h * zoom)))
        
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        out = Image.new(img.mode, (w, h))
        
        crop_w = min(w, new_w)
        crop_h = min(h, new_h)
        
        if new_w >= crop_w:
            crop_x0 = max(0, min(new_w - crop_w, (new_w - crop_w) // 2 - int(round(pan_x * zoom))))
        else:
            crop_x0 = 0
            
        if new_h >= crop_h:
            crop_y0 = max(0, min(new_h - crop_h, (new_h - crop_h) // 2 - int(round(pan_y * zoom))))
        else:
            crop_y0 = 0
            
        crop_x1 = crop_x0 + crop_w
        crop_y1 = crop_y0 + crop_h
        
        cropped = resized.crop((crop_x0, crop_y0, crop_x1, crop_y1))
        
        paste_x = (w - crop_w) // 2
        paste_y = (h - crop_h) // 2
        out.paste(cropped, (paste_x, paste_y))
        return out

    def _render_to_canvas(self, image: Image.Image) -> None:
        """PIL Image をキャンバスにフィットスケールで描画する。"""
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        fit_scale = min(canvas_w / max(1, image.width), canvas_h / max(1, image.height))
        self.display_scale = max(0.01, fit_scale)
        image = image.resize(
            (max(1, int(image.width * self.display_scale)), max(1, int(image.height * self.display_scale))),
            Image.Resampling.BILINEAR,
        )
        self.current_photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        x = (canvas_w - image.width) // 2
        y = (canvas_h - image.height) // 2
        self.canvas.create_image(x, y, anchor="nw", image=self.current_photo, tags=("image",))
        self.canvas.image_origin = (x, y)
        # タイル位置をキャンバス座標に変換して保存
        try:
            layout = getattr(self, "_last_tile_layout", None)
            if layout is not None:
                scale_val = float(self.display_scale)
                canvas_positions = [
                    (
                        x + int(round(l * scale_val)),
                        y + int(round(t * scale_val)),
                        x + int(round(r * scale_val)),
                        y + int(round(b * scale_val)),
                    )
                    for (l, t, r, b) in layout["positions"]
                ]
                layout["canvas_positions"] = canvas_positions
                layout["origin"] = (x, y)
                self._last_tile_layout = layout
        except Exception:
            pass

    def show_array(self, array: np.ndarray) -> None:
        """配列を画像としてキャンバスに表示し、ROIと統計を更新する。"""
        rows = int(self.display_rows.get())
        cols = int(self.display_cols.get())
        if rows * cols > 1:
            image = self._compose_tile_grid(array)
        else:
            img = self._to_display_image(array)
            zoom_val = 1.0
            pan_x = 0.0
            pan_y = 0.0
            if self.tile_assignments:
                zoom_val = float(self.tile_assignments[0].get("zoom", 1.0))
                pan_x = float(self.tile_assignments[0].get("pan_x", 0.0))
                pan_y = float(self.tile_assignments[0].get("pan_y", 0.0))
            image = self._zoom_image(img, zoom_val, pan_x, pan_y)
        self._render_to_canvas(image)
        self.roi.draw_all_rois()
        try:
            self.tiles.draw_active_tile_border()
        except Exception:
            pass
        self.roi.update_roi_stats()

    def _to_display_image(self, array: np.ndarray, window: float | str | None = None, level: float | str | None = None) -> Image.Image:
        data = np.asarray(array, dtype=np.float32)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return Image.fromarray(np.zeros(data.shape, dtype=np.uint8), mode="L")

        # prefer explicit args (may be empty string), then fall back to current input boxes
        if window is None or str(window).strip() == "":
            window = self._float_or_none(self.window_var.get())
        else:
            window = self._float_or_none(window)
        if level is None or str(level).strip() == "":
            level = self._float_or_none(self.level_var.get())
        else:
            level = self._float_or_none(level)

        if window is None or window <= 0:
            lo, hi = np.percentile(finite, [1, 99])
        else:
            center = level if level is not None else float(np.mean(finite))
            lo, hi = center - window / 2.0, center + window / 2.0
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((data - lo) / (hi - lo), 0, 1)
        scaled = np.nan_to_num(scaled, nan=0.0)
        return Image.fromarray((scaled * 255).astype(np.uint8), mode="L")

    def _on_wl_scale_change(self, which: str, value: str) -> None:
        try:
            v = float(value)
        except Exception:
            return
        if which == "w":
            self.window_var.set(str(v))
        else:
            self.level_var.set(str(v))
        # apply interactively to active tile if present, otherwise global
        try:
            if getattr(self, "active_tile", None) is not None and 0 <= self.active_tile < len(self.tile_assignments):
                if which == "w":
                    self.tile_assignments[self.active_tile]["window"] = str(v)
                else:
                    self.tile_assignments[self.active_tile]["level"] = str(v)
            # redraw display
            self.redraw_current()
        except Exception:
            pass

    def _apply_wl_and_redraw(self) -> None:
        # When user clicks Apply, save W/L inputs to active tile (if any) and redraw
        try:
            w = str(self.window_var.get())
            l = str(self.level_var.get())
            if getattr(self, "active_tile", None) is not None and 0 <= self.active_tile < len(self.tile_assignments):
                self.tile_assignments[self.active_tile]["window"] = w
                self.tile_assignments[self.active_tile]["level"] = l
        except Exception:
            pass
        try:
            self.redraw_current()
        except Exception:
            pass

    def _zoom_in(self) -> None:
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if 0 <= tile_idx < len(self.tile_assignments):
            z = float(self.tile_assignments[tile_idx].get("zoom", 1.0))
            new_z = min(z + 0.2, 5.0)
            self.tile_assignments[tile_idx]["zoom"] = new_z
            self.zoom_label.set(f"{int(new_z * 100)}%")
            self.redraw_current()

    def _zoom_out(self) -> None:
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if 0 <= tile_idx < len(self.tile_assignments):
            z = float(self.tile_assignments[tile_idx].get("zoom", 1.0))
            new_z = max(z - 0.2, 0.2)
            self.tile_assignments[tile_idx]["zoom"] = new_z
            self.zoom_label.set(f"{int(new_z * 100)}%")
            self.redraw_current()

    def _reset_zoom(self) -> None:
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if 0 <= tile_idx < len(self.tile_assignments):
            self.tile_assignments[tile_idx]["zoom"] = 1.0
            self.tile_assignments[tile_idx]["pan_x"] = 0.0
            self.tile_assignments[tile_idx]["pan_y"] = 0.0
            self.zoom_label.set("100%")
            self.redraw_current()

    def _update_wl_scales(self, array: np.ndarray) -> None:
        data = np.asarray(array, dtype=np.float32)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return
        lo, hi = np.percentile(finite, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        span = hi - lo
        # set reasonable ranges
        try:
            self.window_scale.configure(from_=1.0, to=max(1.0, span * 2.0))
            self.level_scale.configure(from_=lo, to=hi)
        except Exception:
            pass
        # Do not change `window_var`/`level_var` here so existing behaviour
        # (empty means automatic percentile-based mapping) is preserved.
        # However, if the W/L input boxes are empty, position the scales
        # at their midpoint so the sliders appear centered.
        try:
            # window scale midpoint
            w_from = 1.0
            w_to = max(1.0, span * 2.0)
            w_mid = (w_from + w_to) / 2.0
            # level scale midpoint
            l_from = lo
            l_to = hi
            l_mid = (l_from + l_to) / 2.0
            if not str(self.window_var.get()).strip():
                try:
                    self.window_scale.set(w_mid)
                except Exception:
                    pass
            if not str(self.level_var.get()).strip():
                try:
                    self.level_scale.set(l_mid)
                except Exception:
                    pass
        except Exception:
            pass

    def on_mouse_wheel(self, event: tk.Event) -> None:
        """マウスホイールイベントをズームまたはスライス送りにルーティングする。"""
        if not self.current_series_uid:
            return
        images = self.series.get(self.current_series_uid, [])
        if not images:
            return
        # delta 計算：Windows は event.delta（120の倍数）、X11 は Button-4/5
        if hasattr(event, "num") and event.num in (4, 5):
            delta = -1 if event.num == 4 else 1
        elif hasattr(event, "delta") and event.delta != 0:
            delta = -1 if event.delta > 0 else 1
        else:
            return
        if self.wheel_action.get() == "zoom":
            self._zoom_in() if delta < 0 else self._zoom_out()
        else:
            self._wheel_slice_scroll(delta, images)

    def _wheel_slice_scroll(self, delta: int, images: list) -> None:
        """スライスを delta 分だけスクロールしてUIとアクティブタイルを更新する。"""
        idx = self.active_tile
        if idx is not None and 0 <= idx < len(self.tile_assignments):
            assign = self.tile_assignments[idx]
            image_count = self._get_assignment_slice_count(assign)
        else:
            image_count = len(images)
            
        new_index = min(max(0, self.slice_var.get() + delta), max(0, image_count - 1))
        self.slice_scale.set(new_index)
        self.slice_var.set(new_index)
        
        if idx is not None and 0 <= idx < len(self.tile_assignments):
            self.tile_assignments[idx]["slice_index"] = new_index
        self.refresh_slice()

    def _on_default_shape_changed(self, event: object = None) -> None:
        shape = self.default_shape_cb.get()
        self.roi_shape.set(shape)
        # 設定を永続化
        try:
            self._save_settings()
        except Exception:
            pass

    def _load_settings(self) -> None:
        try:
            if self.settings_path.exists():
                data = json.loads(self.settings_path.read_text(encoding="utf-8"))
                shape = str(data.get("default_roi_shape", "circle"))
                if shape not in {"rectangle", "circle", "polygon"}:
                    shape = "circle"
                self.roi_shape.set(shape)
                self.default_shape_cb.set(shape)
                # do not load saved WL values; keep previous behavior where
                # empty W/L means automatic percentile-based mapping
        except Exception:
            return

    def _save_settings(self) -> None:
        try:
            shape = self.default_shape_cb.get()
        except Exception:
            shape = self.roi_shape.get()
        data = {
            "default_roi_shape": shape,
        }
        # save WL values if present
        try:
            data["window"] = float(self.window_var.get())
            data["level"] = float(self.level_var.get())
        except Exception:
            pass
        try:
            self.settings_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _ensure_offline_assets(self) -> None:
        """3D表示に必要なJavaScriptファイルをローカルにダウンロードして完全オフライン化する。"""
        import urllib.request
        
        web_dir = Path(__file__).resolve().parent.parent / "web"
        web_dir.mkdir(parents=True, exist_ok=True)
        
        assets = {
            "three.min.js": "https://unpkg.com/three@0.128.0/build/three.min.js",
            "OrbitControls.js": "https://unpkg.com/three@0.128.0/examples/js/controls/OrbitControls.js"
        }
        
        for name, url in assets.items():
            path = web_dir / name
            if not path.exists():
                try:
                    self.status_var.set(f"Downloading asset: {name}...")
                    self.update_idletasks()
                    urllib.request.urlretrieve(url, path)
                except Exception as e:
                    print(f"Failed to download {name}: {e}")

    def _on_close(self) -> None:
        try:
            self._save_settings()
        finally:
            try:
                self.web_server.stop()
            except Exception:
                pass
            self.destroy()









    @staticmethod
    def _float_or_none(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    @staticmethod
    def _fmt_opt(val: object, unit: str = "") -> str:
        """None なら '-'、それ以外は値+単位を返す。"""
        return "-" if val is None else f"{val}{unit}"

    def _wl_from_array(self, arr: np.ndarray) -> tuple[str, str]:
        """配南0〔1～99パーセンタイルから WW/WL 文字列を返す。計算不能なら ('', '') を返す。"""
        try:
            finite = arr[np.isfinite(arr)]
            if not finite.size:
                return "", ""
            lo, hi = np.percentile(finite, [1, 99])
            return str(float(hi - lo)), str(float((hi + lo) / 2.0))
        except Exception:
            return "", ""

    def show_metadata(self, image: DicomImage) -> None:
        lines = [
            f"Series: {image.series_description}",
            f"Instance: {image.instance_number}",
            f"Size: {image.columns} x {image.rows}",
            f"TI: {self._fmt_opt(image.inversion_time, ' ms')}",
            f"TE: {self._fmt_opt(image.echo_time, ' ms')}",
            f"b-value: {self._fmt_opt(image.b_value)}",
            f"File: {image.path}",
        ]
        self.meta_text.configure(state="normal")
        self.meta_text.delete("1.0", tk.END)
        self.meta_text.insert("1.0", "\n".join(lines))
        self.meta_text.configure(state="disabled")







    def _current_array(self) -> np.ndarray | None:
        if self.current_source == "map" and self.current_map is not None:
            return self.current_map
        return self.current_image

    def _array_for_tile(self, tile_idx: int) -> np.ndarray | None:
        """タイルに割り当てられたシリーズ・スライスの配列を返す。"""
        if self.current_source == "map" and self.current_map is not None:
            return self.current_map
        if 0 <= tile_idx < len(self.tile_assignments):
            assign = self.tile_assignments[tile_idx]
            uid = assign.get("series_uid")
            if uid and uid in self.series:
                imgs = self.series[uid]
                if imgs:
                    s = int(assign.get("slice_index", 0))
                    return imgs[min(max(0, s), len(imgs) - 1)].pixels
        return self._current_array()

    # ── タイル自動レイアウト ────────────────────────────────────────────

    def _optimal_layout(self, n: int) -> tuple[int, int]:
        """表示シリーズ数 n に対する最適な rows×cols を返す。"""
        if n <= 1:  return 1, 1
        if n <= 2:  return 1, 2
        if n <= 3:  return 1, 3
        if n <= 4:  return 2, 2
        if n <= 6:  return 2, 3
        return 3, 3

    def _apply_auto_layout(self, uids: list[str], rows: int, cols: int) -> None:
        """指定シリーズを自動レイアウトでタイルに割り当てる。"""
        self.display_rows.set(rows)
        self.display_cols.set(cols)
        n = rows * cols
        # レイアウト表示を更新
        try:
            self.tiles.update_layout_display()
        except Exception:
            pass
        self.tile_assignments = []
        self.tile_rois = []
        slice_idx = self.slice_var.get()
        for i in range(n):
            if i < len(uids):
                uid = uids[i]
                imgs = self.series.get(uid, [])
                si = min(slice_idx, len(imgs) - 1) if imgs else 0
                meta = imgs[si].metadata or {} if imgs else {}
                if meta.get("window") is not None and meta.get("level") is not None:
                    win = str(meta.get("window"))
                    lev = str(meta.get("level"))
                else:
                    try:
                        win, lev = self._wl_from_array(imgs[si].pixels) if imgs else ("", "")
                    except Exception:
                        win, lev = "", ""
                self.tile_assignments.append({
                    "series_uid": uid,
                    "slice_index": si,
                    "window": win,
                    "level": lev,
                    "zoom": 1.0,
                    "pan_x": 0.0,
                    "pan_y": 0.0,
                })
            else:
                self.tile_assignments.append({"series_uid": "", "slice_index": 0, "window": "", "level": "", "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0})
            self.tile_rois.append([])
        self.active_tile = 0
        self.roi.active_roi_index = None
        self._sync_ui_to_active_tile()
        self.refresh_slice()
        self.status_var.set(f"{len(uids)} series → {rows}×{cols} レイアウトを自動設定しました")

    # ── WW/WL 右ドラッグ ───────────────────────────────────────────────

    def _on_wl_drag_start(self, event: tk.Event) -> None:
        """右ボタンドラッグ開始：現在の WW/WL とスケールを記録。"""
        try:
            tile_idx = self.active_tile if self.active_tile is not None else 0
            w = self._float_or_none(self.window_var.get())
            l = self._float_or_none(self.level_var.get())
            # W/L 未入力時は画像の統計から推定
            if w is None or w <= 0 or l is None:
                arr = self._array_for_tile(tile_idx)
                if arr is not None:
                    finite = arr[np.isfinite(arr)]
                    if finite.size:
                        lo, hi = np.percentile(finite, [1, 99])
                        if w is None or w <= 0:
                            w = max(1.0, hi - lo)
                        if l is None:
                            l = float((hi + lo) / 2.0)
            self._wl_drag_start = (event.x, event.y)
            self._wl_drag_start_wl = (float(w or 1.0), float(l or 0.0))
        except Exception:
            self._wl_drag_start = None
            self._wl_drag_start_wl = None

    def _on_wl_drag_motion(self, event: tk.Event) -> None:
        """右ボタンドラッグ中：横方向→Window幅、縦方向→Level。"""
        if self._wl_drag_start is None or self._wl_drag_start_wl is None:
            return
        sx, sy = self._wl_drag_start
        w0, l0 = self._wl_drag_start_wl
        dx = event.x - sx
        dy = event.y - sy
        # 相対感度: 横200pxドラッグで Window が倍化/半分
        new_w = max(1e-10, w0 * max(0.01, 1.0 + dx / 200.0))
        # Level 変化は Window 幅に比例（上ドラッグ→ Level 上昇）
        new_l = l0 - dy * w0 / 200.0
        self.window_var.set(f"{new_w:.2f}")
        self.level_var.set(f"{new_l:.2f}")
        # アクティブタイルの WL を更新
        tile_idx = self.active_tile
        if tile_idx is not None and 0 <= tile_idx < len(self.tile_assignments):
            self.tile_assignments[tile_idx]["window"] = str(new_w)
            self.tile_assignments[tile_idx]["level"] = str(new_l)
        self.redraw_current()
        self.status_var.set(f"W={new_w:.1f}  L={new_l:.1f}  (右ドラッグで調整中)")

    # ── 画像移動（Pan）ドラッグ ──────────────────────────────────────────

    def _on_pan_start(self, event: tk.Event) -> None:
        """ドラッグ開始時のマウス座標と現在の pan 値を記録。"""
        try:
            self.canvas.focus_set()
        except Exception:
            pass
            
        idx = self._tile_index_at_canvas_coords(event.x, event.y)
        if idx is not None and 0 <= idx < len(self.tile_assignments):
            if idx != self.active_tile:
                self.active_roi_index = None
                self.active_tile = idx
                try:
                    self._draw_active_tile_border()
                except Exception:
                    pass
                self.roi.draw_all_rois()
                self.roi._update_roi_listbox()
                try:
                    self._sync_ui_to_active_tile()
                except Exception:
                    pass
                    
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if 0 <= tile_idx < len(self.tile_assignments):
            assign = self.tile_assignments[tile_idx]
            pan_x = float(assign.get("pan_x", 0.0))
            pan_y = float(assign.get("pan_y", 0.0))
            self._pan_start = (event.x, event.y)
            self._pan_start_val = (pan_x, pan_y)
        else:
            self._pan_start = None
            self._pan_start_val = None

    def _on_pan_motion(self, event: tk.Event) -> None:
        """ドラッグ中に画像をスクロール移動（pan）させる。"""
        if getattr(self, "_pan_start", None) is None or getattr(self, "_pan_start_val", None) is None:
            return
        sx, sy = self._pan_start
        px0, py0 = self._pan_start_val
        
        dx_canvas = event.x - sx
        dy_canvas = event.y - sy
        
        tile_idx = self.active_tile if self.active_tile is not None else 0
        zoom = 1.0
        if 0 <= tile_idx < len(self.tile_assignments):
            zoom = float(self.tile_assignments[tile_idx].get("zoom", 1.0))
            
        # 画像ピクセル移動量 = キャンバス移動量 / (表示スケール * タイルのズーム率)
        scale = self.display_scale * zoom
        dx_pixels = dx_canvas / max(scale, 1e-6)
        dy_pixels = dy_canvas / max(scale, 1e-6)
        
        new_pan_x = px0 + dx_pixels
        new_pan_y = py0 + dy_pixels
        
        if 0 <= tile_idx < len(self.tile_assignments):
            self.tile_assignments[tile_idx]["pan_x"] = new_pan_x
            self.tile_assignments[tile_idx]["pan_y"] = new_pan_y
            
        self.redraw_current()

    def show_3d_view(self) -> None:
        """アクティブタイルのシリーズデータをWebGL 3Dボリュームとしてブラウザで表示する。"""
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if not (0 <= tile_idx < len(self.tile_assignments)):
            messagebox.showinfo("3D View", "アクティブなタイルがありません。")
            return
            
        assign = self.tile_assignments[tile_idx]
        uid = assign.get("series_uid")
        if not uid or uid not in self.series:
            messagebox.showinfo("3D View", "選択中のタイルに画像シリーズが割り当てられていません。")
            return
            
        imgs = self.series[uid]
        if not imgs:
            messagebox.showinfo("3D View", "画像シリーズが空です。")
            return
            
        # 1. 3D配列データの抽出と [0-255] 正規化
        try:
            # 各スライスの2Dピクセルデータをスタックして 3D ボクセルを作成 (Depth, Height, Width)
            all_pixels = np.stack([img.pixels for img in imgs], axis=0)
            
            p_min = all_pixels.min()
            p_max = all_pixels.max()
            if p_max > p_min:
                # 0 - 255 に正規化
                norm = ((all_pixels - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
            else:
                norm = np.zeros_like(all_pixels, dtype=np.uint8)
        except Exception as e:
            messagebox.showerror("3D Data Error", f"3Dボクセルデータの生成に失敗しました: {e}")
            return
            
        # 各スライスサイズ、およびピクセル間隔とスライス厚みをメタデータから取得
        d, h, w = norm.shape
        first_img = imgs[0]
        meta = getattr(first_img, "metadata", {}) or {}
        px_spacing = meta.get("pixel_spacing", [1.0, 1.0])
        spacing_x = float(px_spacing[1])
        spacing_y = float(px_spacing[0])
        spacing_z = float(meta.get("slice_spacing", 1.0))

        # 2. オンメモリキャッシュへの書き込み (volume.bin)
        # ヘッダー: uint32 width, uint32 height, uint32 depth, float32 sp_x, float32 sp_y, float32 sp_z
        header = struct.pack("<IIIf   f   f", w, h, d, spacing_x, spacing_y, spacing_z)
        self.web_server.volume_data = header + norm.tobytes()
            
        # 3. WebServer 起動とブラウザオープン
        try:
            port = self.web_server.start()
            url = f"http://127.0.0.1:{port}/index.html"
            webbrowser.open(url)
            self.status_var.set(f"3Dビューワーを起動しました: {url}")
        except Exception as e:
            messagebox.showerror("3D Server Error", f"WebGLサーバーの起動に失敗しました: {e}")

    def _sync_ui_to_active_tile(self) -> None:
        """UI状態（メタデータ・スライダー・リストボックス選択・WL・ズーム）を現在アクティブなタイルに同期する。"""
        idx = self.active_tile
        if idx is None or not (0 <= idx < len(self.tile_assignments)):
            return
        assign = self.tile_assignments[idx]
        uid = assign.get("series_uid")
        
        # 1. WW/WL, Zoom UI同期
        try:
            self.window_var.set(str(assign.get("window", "")))
            self.level_var.set(str(assign.get("level", "")))
            valz = assign.get("zoom", 1.0)
            self.zoom_label.set(f"{int(float(valz) * 100)}%")
        except Exception:
            pass
            
        if not uid or uid not in self.series:
            return
            
        # 2. current_series_uid の同期
        self.current_series_uid = uid
        imgs = self.series.get(uid, [])
        
        # 3. リストボックスの選択同期
        try:
            if uid in self.series_list_uids:
                list_idx = self.series_list_uids.index(uid)
                self.series_list.selection_clear(0, tk.END)
                self.series_list.selection_set(list_idx)
                self.series_list.see(list_idx)
        except Exception:
            pass
            
        # 4. スライスバー範囲と現在値の同期
        image_count = self._get_assignment_slice_count(assign)
        self.slice_scale.configure(to=max(0, image_count - 1))
        
        slice_idx = int(assign.get("slice_index", 0))
        slice_idx = min(max(0, slice_idx), max(0, image_count - 1))
        self.slice_var.set(slice_idx)
        try:
            self.slice_scale.set(slice_idx)
        except Exception:
            pass
        self.slice_label.configure(text=f"{slice_idx + 1} / {image_count}")
        
        # 5. メタデータ表示同期および WL 同期
        view_plane = assign.get("view_plane", "axial")
        if view_plane == "axial":
            if imgs:
                self.show_metadata(imgs[slice_idx])
                try:
                    self._update_wl_scales(imgs[slice_idx].pixels)
                except Exception:
                    pass
        else:
            self.show_metadata(imgs[0])
            vol_info = self.get_series_volume(uid)
            if vol_info:
                vol, dx, dy, dz = vol_info
                D, H, W = vol.shape
                if view_plane == "sagittal":
                    x_idx = min(max(0, slice_idx), W - 1)
                    slice_raw = vol[:, :, x_idx]
                    img_pil = Image.fromarray(slice_raw)
                    new_h = int(round(D * dz / dy))
                    img_pil = img_pil.resize((H, new_h), Image.Resampling.BILINEAR)
                    pixels_rec = np.flipud(np.array(img_pil))
                else:
                    y_idx = min(max(0, slice_idx), H - 1)
                    slice_raw = vol[:, y_idx, :]
                    img_pil = Image.fromarray(slice_raw)
                    new_h = int(round(D * dz / dx))
                    img_pil = img_pil.resize((W, new_h), Image.Resampling.BILINEAR)
                    pixels_rec = np.flipud(np.array(img_pil))
                try:
                    self._update_wl_scales(pixels_rec)
                except Exception:
                    pass

    # ── TileManager へのラッパー ─────────────────────────────────────────────


    def _tile_index_at_canvas_coords(self, cx: int, cy: int) -> int | None:
        """TileManager.tile_index_at_canvas_coords への委譲。"""
        return self.tiles.tile_index_at_canvas_coords(cx, cy)

    def _draw_active_tile_border(self) -> None:
        """TileManager.draw_active_tile_border への委譲。"""
        self.tiles.draw_active_tile_border()

    def _clear_drag_state(self) -> None:
        """TileManager.clear_drag_state への委譲。"""
        self.tiles.clear_drag_state()

    def _get_assignment_slice_count(self, assign: dict) -> int:
        uid = assign.get("series_uid")
        if not uid or uid not in self.series:
            return 0
        view_plane = assign.get("view_plane", "axial")
        if view_plane in {"sagittal", "coronal"}:
            vol_info = self.get_series_volume(uid)
            if vol_info:
                vol, dx, dy, dz = vol_info
                if view_plane == "sagittal":
                    return vol.shape[2] # W
                else:
                    return vol.shape[1] # H
        return len(self.series[uid]) # D

    def get_series_volume(self, series_uid: str) -> tuple[np.ndarray, float, float, float] | None:
        """Returns the 3D volume array and physical spacings (dx, dy, dz) for a series, with caching."""
        if not series_uid:
            return None
        if series_uid in self._volume_cache:
            return self._volume_cache[series_uid]
            
        imgs = self.series.get(series_uid, [])
        if not imgs:
            return None
            
        # Instance number順に並べ替えてスタック
        imgs_sorted = sorted(imgs, key=lambda x: x.instance_number)
        
        try:
            vol = np.stack([img.pixels for img in imgs_sorted], axis=0) # (D, H, W)
        except Exception as e:
            print(f"Failed to stack volume: {e}")
            return None
            
        first_img = imgs_sorted[0]
        meta = getattr(first_img, "metadata", {}) or {}
        px_spacing = meta.get("pixel_spacing", [1.0, 1.0])
        dx = float(px_spacing[1])
        dy = float(px_spacing[0])
        dz = float(meta.get("slice_spacing", 1.0))
        
        res = (vol, dx, dy, dz)
        self._volume_cache[series_uid] = res
        return res

    def enable_mpr_view(self) -> None:
        """MPR（多断面再構成）表示モード（2x2グリッド、Axial/Sagittal/Coronal）を有効化する。"""
        if not self.current_series_uid:
            messagebox.showinfo("MPR View", "シリーズ画像が読み込まれていません。")
            return
            
        # レイアウトを 1x3 に設定
        self.display_rows.set(1)
        self.display_cols.set(3)
        
        uid = self.current_series_uid
        imgs = self.series.get(uid, [])
        if not imgs:
            return
            
        vol_info = self.get_series_volume(uid)
        if not vol_info:
            messagebox.showerror("MPR Error", "3Dボリュームデータの構築に失敗しました。")
            return
            
        vol, dx, dy, dz = vol_info
        D, H, W = vol.shape
        
        # 初期表示スライスインデックス（それぞれの中央）
        z_mid = D // 2
        y_mid = H // 2
        x_mid = W // 2
        
        # 輝度初期範囲の計算用
        meta = imgs[z_mid].metadata or {} if imgs else {}
        if meta.get("window") is not None and meta.get("level") is not None:
            win = str(meta.get("window"))
            lev = str(meta.get("level"))
        else:
            win, lev = self._wl_from_array(imgs[z_mid].pixels) if imgs else ("", "")
        
        self.tile_assignments = [
            # Tile 0: Axial
            {"series_uid": uid, "slice_index": z_mid, "view_plane": "axial", "window": win, "level": lev, "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
            # Tile 1: Sagittal
            {"series_uid": uid, "slice_index": x_mid, "view_plane": "sagittal", "window": win, "level": lev, "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
            # Tile 2: Coronal
            {"series_uid": uid, "slice_index": y_mid, "view_plane": "coronal", "window": win, "level": lev, "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        ]
        
        self.tile_rois = [[] for _ in range(3)]
        self.active_tile = 0
        
        # リフレッシュと同期
        self.tiles.update_layout_display()
        self._sync_ui_to_active_tile()
        self.refresh_slice()
        
        self.status_var.set("MPR多断面表示を有効にしました（左: Axial, 中央: Sagittal, 右: Coronal）")

    def generate_curved_mpr(self) -> None:
        """選択中の多角形ROI（Polygon）をガイドラインとし、3Dボリュームから曲線断面（カーブドMPR）を抽出・生成して登録する。"""
        if not self.current_series_uid:
            return
            
        geom = self.roi._active_roi_geom()
        if geom is None or geom.get("shape") != "polygon" or not geom.get("points"):
            messagebox.showwarning(
                "Curved MPR",
                "多角形（Polygon）ROIを選択した状態で実行してください。\n"
                "画像上の血管や目的の経路に沿って複数点を追加した多角形ROIをガイドとして使用します。"
            )
            return
            
        uid = self.current_series_uid
        vol_info = self.get_series_volume(uid)
        if not vol_info:
            messagebox.showerror("Curved MPR Error", "3Dボリュームの構築に失敗しました。")
            return
            
        vol, dx, dy, dz = vol_info
        points = geom["points"]
        
        # 1. 曲線サンプリングと切り出しの実行
        try:
            self.status_var.set("Curved MPR画像を再構成中...")
            self.update_idletasks()
            
            curved_pixels = self._compute_curved_mpr_array(vol, dx, dy, dz, points)
            if curved_pixels is None:
                raise ValueError("出力画像が空になりました。")
        except Exception as e:
            messagebox.showerror("Curved MPR Error", f"再構成の計算に失敗しました:\n{e}")
            self.status_var.set("Curved MPR再構成エラー")
            return
            
        # 2. 新規のモックDICOMシリーズとして登録
        curved_series_uid = f"Curved-MPR: {geom['label']}"
        first_img = self.series[uid][0]
        
        # 1枚のみのスライススタックにする
        mock_img = DicomImage(
            path=first_img.path,
            series_uid=curved_series_uid,
            series_description=curved_series_uid,
            instance_number=1,
            rows=curved_pixels.shape[0],
            columns=curved_pixels.shape[1],
            echo_time=first_img.echo_time,
            inversion_time=first_img.inversion_time,
            b_value=first_img.b_value,
            position=(0.0, 0.0, 0.0),
            pixels=curved_pixels,
            metadata={
                "transfer_syntax": "CurvedMPR",
                "sop_instance_uid": f"{curved_series_uid}-slice-0",
                "rescale_slope": 1.0,
                "rescale_intercept": 0.0,
                "pixel_spacing": [1.0, 1.0],
                "slice_spacing": 1.0,
            }
        )
        
        # キャッシュとシリーズ登録
        self._volume_cache.clear()
        self.series[curved_series_uid] = [mock_img]
        
        # UIのリストボックス更新
        self.series_list.delete(0, tk.END)
        self.series_list_uids = []
        for s_uid, images in self.series.items():
            first = images[0]
            label = f"{first.series_description}  ({len(images)} images)"
            self.series_list.insert(tk.END, label)
            self.series_list.itemconfig(tk.END, foreground="#111111")
            self.series_list_uids.append(s_uid)
            
        # 新シリーズの自動選択と表示
        sel_idx = self.series_list_uids.index(curved_series_uid)
        self.series_list.selection_clear(0, tk.END)
        self.series_list.selection_set(sel_idx)
        self.on_series_select()
        
        # 単一画面に自動レイアウト
        self.display_rows.set(1)
        self.display_cols.set(1)
        self.tiles.update_layout_display()
        
        tile_idx = self.active_tile if self.active_tile is not None else 0
        if tile_idx < len(self.tile_assignments):
            self.tile_assignments[tile_idx] = {
                "series_uid": curved_series_uid,
                "slice_index": 0,
                "view_plane": "axial",
                "window": "",
                "level": "",
                "zoom": 1.0,
                "pan_x": 0.0,
                "pan_y": 0.0
            }
            
        self.refresh_slice()
        self._sync_ui_to_active_tile()
        
        self.status_var.set(f"Curved MPR画像を生成しました: {curved_series_uid}")
        messagebox.showinfo("Curved MPR", f"曲線断面の再構成が完了しました！\nシリーズ '{curved_series_uid}' としてリストに追加しました。")

    def _compute_curved_mpr_array(
        self, vol: np.ndarray, dx: float, dy: float, dz: float, points: list[tuple[float, float]]
    ) -> np.ndarray | None:
        """多点リストに沿って3Dボリュームから曲線断面を切り出してリサイズ・アスペクト比調整を行う。"""
        if len(points) < 2:
            return None
            
        D, H, W = vol.shape
        
        # 1. 点群間を1ピクセル刻み（XY平面）で密に線形補完してパスを作る
        dense_path = []
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i+1]
            dist = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
            steps = max(1, int(round(dist)))
            for s in range(steps):
                t = s / steps
                x = p1[0] + t * (p2[0] - p1[0])
                y = p1[1] + t * (p2[1] - p1[1])
                dense_path.append((x, y))
        dense_path.append(points[-1])
        
        M = len(dense_path)
        if M < 2:
            return None
            
        # 2. 各サンプリング点においてZ軸方向にボクセル列をバイリニア補補完抽出
        curved_raw = np.zeros((D, M), dtype=np.float32)
        for k, (x, y) in enumerate(dense_path):
            x = max(0.0, min(float(x), W - 1.001))
            y = max(0.0, min(float(y), H - 1.001))
            
            xf = int(x)
            xc = xf + 1
            yf = int(y)
            yc = yf + 1
            
            tx = x - xf
            ty = y - yf
            
            # 各Zスライスの値をブレンド
            v_yf_xf = vol[:, yf, xf]
            v_yf_xc = vol[:, yf, xc]
            v_yc_xf = vol[:, yc, xf]
            v_yc_xc = vol[:, yc, xc]
            
            col = (1.0 - tx) * (1.0 - ty) * v_yf_xf + \
                  tx * (1.0 - ty) * v_yf_xc + \
                  (1.0 - tx) * ty * v_yc_xf + \
                  tx * ty * v_yc_xc
            curved_raw[:, k] = col
            
        # 3. 物理サイズアスペクト比にリサイズ (PIL)
        # 横方向は 1.0 単位 (dx mm)、縦方向はスライス間隔 (dz mm)
        new_h = int(round(D * dz / dx))
        if new_h < 1:
            new_h = 1
            
        img_pil = Image.fromarray(curved_raw)
        img_pil = img_pil.resize((M, new_h), Image.Resampling.BILINEAR)
        curved_rescaled = np.array(img_pil)
        # 上下反転（Z軸の向きを標準医療用表示に合わせる）
        curved_rescaled = np.flipud(curved_rescaled)
        return curved_rescaled

    def save_active_slice_image(self) -> None:
        """アクティブなタイルの現在の表示スライスを画像ファイル（PNG/JPEG）として保存する。"""
        if not self.current_series_uid:
            messagebox.showwarning("Save Image", "No image loaded.")
            return
            
        # アクティブタイルの情報を取得
        idx = self.active_tile if self.active_tile is not None else 0
        if idx >= len(self.tile_assignments):
            messagebox.showwarning("Save Image", "No active tile found.")
            return
            
        assign = self.tile_assignments[idx]
        series_uid = assign.get("series_uid")
        if not series_uid:
            messagebox.showwarning("Save Image", "No series loaded in active tile.")
            return
            
        slice_idx = int(assign.get("slice_index", 0))
        view_plane = assign.get("view_plane", "axial")
        
        # 配列データを取得
        imgs = self.series.get(series_uid) if series_uid in self.series else None
        if not imgs:
            if self.current_image is not None:
                arr = self.current_image
                win = self.window_var.get()
                lev = self.level_var.get()
            else:
                messagebox.showwarning("Save Image", "No image found in active tile.")
                return
        else:
            if view_plane == "axial":
                arr = imgs[min(max(0, slice_idx), len(imgs) - 1)].pixels
            else:
                vol_info = self.get_series_volume(series_uid)
                if vol_info:
                    vol, dx, dy, dz = vol_info
                    D, H, W = vol.shape
                    if view_plane == "sagittal":
                        x_idx = min(max(0, slice_idx), W - 1)
                        slice_raw = vol[:, :, x_idx]
                        img_pil = Image.fromarray(slice_raw)
                        new_h = int(round(D * dz / dy))
                        img_pil = img_pil.resize((H, new_h), Image.Resampling.BILINEAR)
                        arr = np.flipud(np.array(img_pil))
                    else: # coronal
                        y_idx = min(max(0, slice_idx), H - 1)
                        slice_raw = vol[:, y_idx, :]
                        img_pil = Image.fromarray(slice_raw)
                        new_h = int(round(D * dz / dx))
                        img_pil = img_pil.resize((W, new_h), Image.Resampling.BILINEAR)
                        arr = np.flipud(np.array(img_pil))
                else:
                    arr = imgs[0].pixels
            
            win = assign.get("window", "")
            lev = assign.get("level", "")

        # 表示画像へ変換 (WL適用)
        img = self._to_display_image(arr, window=win, level=lev)
        
        # ファイル保存ダイアログ
        file_path = filedialog.asksaveasfilename(
            title="Save Active Slice Image",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")]
        )
        if not file_path:
            return
            
        try:
            img.save(file_path)
            self.status_var.set(f"Saved slice image to: {Path(file_path).name}")
            messagebox.showinfo("Save Success", f"画像を保存しました:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"画像の保存に失敗しました:\n{e}")

    def export_series_as_nifti(self) -> None:
        """選択されているシリーズをNIfTIファイルとしてエクスポートする。"""
        if not self.current_series_uid:
            messagebox.showwarning("Export Series", "No series selected.")
            return
            
        uid = self.current_series_uid
        imgs = self.series.get(uid, [])
        if not imgs:
            messagebox.showwarning("Export Series", "Selected series has no images.")
            return
            
        # アクティブタイルの断面（view_plane）情報を取得
        idx = self.active_tile if self.active_tile is not None else 0
        assign = self.tile_assignments[idx] if (idx is not None and idx < len(self.tile_assignments)) else {}
        view_plane = assign.get("view_plane", "axial")
        
        # ファイル保存ダイアログを開く
        file_path = filedialog.asksaveasfilename(
            title=f"Export Series as NIfTI ({view_plane.upper()} view)",
            defaultextension=".nii",
            filetypes=[("NIfTI File", "*.nii"), ("Compressed NIfTI File", "*.nii.gz"), ("All Files", "*.*")]
        )
        if not file_path:
            return
            
        try:
            vol_info = self.get_series_volume(uid)
            if not vol_info:
                messagebox.showwarning("Export Series", "3Dボリュームの再構成に失敗しました。")
                return
            orig_vol, dx, dy, dz = vol_info
            D, H, W = orig_vol.shape
            
            # 各断面（view_plane）の定義に沿って、出力配列と物理スケールを構築
            if view_plane == "axial":
                try:
                    imgs_sorted = sorted(imgs, key=lambda x: x.position[2] if x.position else x.instance_number)
                except Exception:
                    imgs_sorted = sorted(imgs, key=lambda x: x.instance_number)
                
                h = imgs_sorted[0].rows
                w = imgs_sorted[0].columns
                d = len(imgs_sorted)
                
                vol = np.zeros((w, h, d), dtype=np.float32)
                for z, img in enumerate(imgs_sorted):
                    pix = img.pixels.astype(np.float32)
                    slice_2d = np.flipud(pix).T
                    vol[:, :, z] = slice_2d
                    
                spacing_x = dx
                spacing_y = dy
                spacing_z = dz
                
            elif view_plane == "sagittal":
                # Z解像度をアスペクト比に合わせてリサイズ
                new_h = int(round(D * dz / dy))
                if new_h < 1:
                    new_h = 1
                
                w = H
                h = new_h
                d = W
                
                vol = np.zeros((w, h, d), dtype=np.float32)
                for x in range(W):
                    slice_raw = orig_vol[:, :, x]
                    img_pil = Image.fromarray(slice_raw)
                    img_pil = img_pil.resize((H, new_h), Image.Resampling.BILINEAR)
                    vol[:, :, x] = np.array(img_pil).T
                    
                spacing_x = dy
                spacing_y = dy
                spacing_z = dx
                
            else:  # coronal
                # Z解像度をアスペクト比に合わせてリサイズ
                new_h = int(round(D * dz / dx))
                if new_h < 1:
                    new_h = 1
                
                w = W
                h = new_h
                d = H
                
                vol = np.zeros((w, h, d), dtype=np.float32)
                for y in range(H):
                    slice_raw = orig_vol[:, y, :]
                    img_pil = Image.fromarray(slice_raw)
                    img_pil = img_pil.resize((W, new_h), Image.Resampling.BILINEAR)
                    vol[:, :, y] = np.array(img_pil).T
                    
                spacing_x = dx
                spacing_y = dx
                spacing_z = dy
                
            # NIfTI-1 ヘッダーを作成 (348 bytes)
            header = bytearray(348)
            
            # sizeof_hdr = 348
            struct.pack_into("<i", header, 0, 348)
            # dim[8] = [3, w, h, d, 1, 1, 1, 1]
            struct.pack_into("<" + "h" * 8, header, 40, 3, w, h, d, 1, 1, 1, 1)
            # datatype = 16 (float32)
            struct.pack_into("<h", header, 70, 16)
            # bitpix = 32
            struct.pack_into("<h", header, 72, 32)
            # pixdim[8] = [1.0, spacing_x, spacing_y, spacing_z, 1.0, 1.0, 1.0, 1.0]
            struct.pack_into("<" + "f" * 8, header, 76, 1.0, spacing_x, spacing_y, spacing_z, 1.0, 1.0, 1.0, 1.0)
            # vox_offset = 352.0
            struct.pack_into("<f", header, 108, 352.0)
            # scl_slope = 1.0, scl_inter = 0.0
            struct.pack_into("<f", header, 112, 1.0)
            struct.pack_into("<f", header, 116, 0.0)
            
            # active tile W/L を取得して cal_min, cal_max を計算してヘッダーにパッキングする
            w_val = self._float_or_none(assign.get("window", ""))
            l_val = self._float_or_none(assign.get("level", ""))
            if w_val is None:
                w_val = self._float_or_none(self.window_var.get())
            if l_val is None:
                l_val = self._float_or_none(self.level_var.get())
                
            if w_val is not None and l_val is not None and w_val > 0:
                cal_min = float(l_val - w_val / 2.0)
                cal_max = float(l_val + w_val / 2.0)
            else:
                finite = vol[np.isfinite(vol)]
                if finite.size:
                    lo, hi = np.percentile(finite, [1, 99])
                    cal_min = float(lo)
                    cal_max = float(hi)
                else:
                    cal_min = 0.0
                    cal_max = 255.0
                    
            struct.pack_into("<f", header, 120, cal_min)
            struct.pack_into("<f", header, 124, cal_max)
            
            # qform_code = 1, sform_code = 1 をセット (ビューワーでの自動方向推定を有効化)
            struct.pack_into("<h", header, 252, 1)
            struct.pack_into("<h", header, 254, 1)
            
            # 各view_planeに応じたsform (srow_x/y/z) アフィンアライメント行列を構築して埋め込む
            if view_plane == "axial":
                sx = [spacing_x, 0.0, 0.0, 0.0]
                sy = [0.0, spacing_y, 0.0, 0.0]
                sz = [0.0, 0.0, spacing_z, 0.0]
            elif view_plane == "sagittal":
                sx = [0.0, 0.0, spacing_z, 0.0]
                sy = [spacing_x, 0.0, 0.0, 0.0]
                sz = [0.0, spacing_y, 0.0, 0.0]
            else:  # coronal
                sx = [spacing_x, 0.0, 0.0, 0.0]
                sy = [0.0, 0.0, spacing_z, 0.0]
                sz = [0.0, spacing_y, 0.0, 0.0]
                
            struct.pack_into("<ffff", header, 280, *sx)
            struct.pack_into("<ffff", header, 296, *sy)
            struct.pack_into("<ffff", header, 312, *sz)
            
            # magic = b"n+1\x00"
            header[344:348] = b"n+1\x00"
            
            # 352バイトアライメント用のパディング (4 bytes)
            padding = b"\x00" * 4
            
            # ボリュームデータをFortran順（order='F'）でバイナリ化
            voxel_bytes = vol.tobytes(order='F')
            
            # 出力（.gz拡張子の場合はGzip圧縮）
            if file_path.endswith(".gz"):
                with gzip.open(file_path, "wb") as f:
                    f.write(header)
                    f.write(padding)
                    f.write(voxel_bytes)
            else:
                with open(file_path, "wb") as f:
                    f.write(header)
                    f.write(padding)
                    f.write(voxel_bytes)
                    
            self.status_var.set(f"Exported series to NIfTI ({view_plane}): {Path(file_path).name}")
            messagebox.showinfo("Export Success", f"シリーズをNIfTI({view_plane}面)として出力しました:\n{file_path}")
            
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            messagebox.showerror("Export Error", f"NIfTIエクスポートに失敗しました:\n{e}")

    def delete_selected_series(self) -> None:
        """選択されているシリーズをリストおよびメモリから削除する。"""
        selection = self.series_list.curselection()
        if not selection:
            messagebox.showwarning("Delete Series", "削除するシリーズを選択してください。")
            return
            
        # 削除の確認ダイアログ
        if not messagebox.askyesno("Delete Series", f"選択された {len(selection)} 件のシリーズを削除しますか？"):
            return
            
        # 選択された UID を特定
        deleted_uids = []
        for idx in reversed(selection):  # インデックスのズレ防止のため逆順で処理
            uid = self.series_list_uids[idx]
            deleted_uids.append(uid)
            
            # メモリから削除
            self.series.pop(uid, None)
            self._volume_cache.pop(uid, None)
            
        # タイル割り当てのクリーンアップ（描画エラー回避）
        for assign in self.tile_assignments:
            if assign.get("series_uid") in deleted_uids:
                assign["series_uid"] = ""
                assign["slice_index"] = 0
                assign["window"] = ""
                assign["level"] = ""
                
        # シリーズリストUIを再構築
        self.series_list.delete(0, tk.END)
        self.series_list_uids = []
        for uid, images in self.series.items():
            first = images[0]
            label = f"{first.series_description}  ({len(images)} images)"
            self.series_list.insert(tk.END, label)
            self.series_list.itemconfig(tk.END, foreground="#111111")
            self.series_list_uids.append(uid)
            
        # アクティブシリーズが削除された場合、別のシリーズを選択
        if self.current_series_uid in deleted_uids:
            if self.series_list_uids:
                self.series_list.selection_set(0)
                self.on_series_select()
            else:
                self.current_series_uid = None
                self.current_image = None
                self.current_map = None
                self.slice_scale.configure(to=0)
                self.slice_var.set(0)
                self.slice_label.configure(text="0 / 0")
                # キャンバスをクリア
                self.canvas.delete("all")
                self.status_var.set("No series loaded")
        else:
            # 削除後にリストの選択状態を更新
            if self.current_series_uid in self.series_list_uids:
                new_sel = self.series_list_uids.index(self.current_series_uid)
                self.series_list.selection_set(new_sel)
            self.refresh_slice()


def main() -> None:
    app = MRIWorkbench()
    app.mainloop()


if __name__ == "__main__":
    main()
