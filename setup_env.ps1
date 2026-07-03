# ============================================================
# MRI-Workbench 初回セットアップスクリプト
# 実行方法: PowerShell で .\setup_env.ps1
# ============================================================
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$SystemPython = "C:\Users\amano\AppData\Local\Programs\Python\Python312\python.exe"

Write-Host ""
Write-Host "=== MRI-Workbench 環境セットアップ ===" -ForegroundColor Cyan
Write-Host ""

# Python の存在確認
if (-not (Test-Path $SystemPython)) {
    Write-Error "Python が見つかりません: $SystemPython"
    exit 1
}

# 既存 .venv を削除して作り直す
if (Test-Path "$Root\.venv") {
    Write-Host "既存の .venv を削除中..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "$Root\.venv"
}

Write-Host "仮想環境を作成中 (.venv)..." -ForegroundColor White
& $SystemPython -m venv "$Root\.venv"

Write-Host "依存パッケージをインストール中..." -ForegroundColor White
& "$Root\.venv\Scripts\pip" install --upgrade pip
& "$Root\.venv\Scripts\pip" install pydicom numpy Pillow PyInstaller

# 不要ファイルの削除
Write-Host ""
Write-Host "不要ファイルを削除中..." -ForegroundColor Yellow
$toDelete = @("build", ".pytest_cache", "run_log.txt")
foreach ($item in $toDelete) {
    $path = "$Root\$item"
    if (Test-Path $path) {
        Remove-Item -Recurse -Force $path
        Write-Host "  削除: $item"
    }
}

Write-Host ""
Write-Host "=== セットアップ完了！ ===" -ForegroundColor Green
Write-Host ""
Write-Host "起動方法:"
Write-Host "  run_desktop.bat  ... GUIアプリを起動"
Write-Host "  build_exe.ps1    ... EXEをビルド (dist\MRI Workbench.exe)"
Write-Host ""
