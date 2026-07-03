import sys
import socket
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading


class LocalWebServer:
    """Python 標準 of http.server を別スレッドで走らせる軽量Webサーバー。

    app/web/ ディレクトリ以下の HTML, JS, CSS などの静的ファイルを配信する。
    """

    def __init__(self) -> None:
        self.port: int = 0
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        
        # ボリュームデータのオンメモリキャッシュ（ディスク書き込みを排除して高速・安定化）
        self.volume_data: bytes | None = None
        
        # PyInstaller ビルド時は sys._MEIPASS 内から静的ファイルを読み込む
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            self.web_dir: Path = Path(sys._MEIPASS) / "app" / "web"
        else:
            self.web_dir: Path = Path(__file__).resolve().parent.parent / "web"

        # Webアセット用ディレクトリを自動作成
        self.web_dir.mkdir(parents=True, exist_ok=True)

    def start(self) -> int:
        """サーバーを空きポートで起動し、ポート番号を返す。既に起動している場合はそのポートを返す。"""
        if self.server is not None:
            return self.port

        web_dir_str = str(self.web_dir)
        server_instance = self

        class CustomHandler(SimpleHTTPRequestHandler):
            def log_error_to_file(self, err_msg: str) -> None:
                try:
                    # ワークスペース直下にエラーログを出力
                    log_path = Path("C:/Users/amano/Desktop/MRI-Workbench/server_error.log")
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(err_msg + "\n")
                except Exception:
                    pass

            def translate_path(self, path: str) -> str:
                try:
                    # SimpleHTTPRequestHandler.__init__ が directory 属性を os.getcwd() で
                    # 上書きしてしまうため、パス解決(translate_path)の直前に強制的に再セットする
                    self.directory = web_dir_str
                    return super().translate_path(path)
                except Exception as e:
                    import traceback
                    self.log_error_to_file(f"Error in translate_path: {e}\n{traceback.format_exc()}")
                    raise

            def do_GET(self) -> None:
                try:
                    # パス解析（クエリパラメータやフラグメントをトリミング）
                    clean_path = self.path.split("?", 1)[0].split("#", 1)[0]
                    self.log_error_to_file(f"GET Request received: {self.path} (clean: {clean_path})")

                    if clean_path == "/volume.bin":
                        data = server_instance.volume_data
                        if data is None:
                            self.log_error_to_file("-> Error: volume_data is None in memory!")
                            self.send_error(404, "Volume data not ready")
                            return
                        
                        self.log_error_to_file(f"-> Serving volume.bin from memory. Size: {len(data)} bytes")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                        self.end_headers()
                        self.wfile.write(data)
                        self.log_error_to_file("-> Served volume.bin successfully.")
                        return
                    
                    # その他のリクエスト（HTML/CSS/JS等）は親クラスの静的ファイル配信に任せる
                    super().do_GET()
                    self.log_error_to_file(f"-> Served static path: {clean_path}")
                except Exception as e:
                    import traceback
                    self.log_error_to_file(f"Error in do_GET: {e}\n{traceback.format_exc()}")
                    raise

            def log_message(self, format: str, *args: any) -> None:
                # PyInstaller の --windowed モードでは sys.stderr が None になるため、
                # 標準のログ出力を無効化してクラッシュを防ぐ。
                pass

            def end_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                super().end_headers()

        # 空きポートの動的探索
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), CustomHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        return self.port

    def stop(self) -> None:
        """サーバーを安全にシャットダウンする。"""
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
            self.server = None
            self.thread = None
            self.port = 0
            self.volume_data = None

