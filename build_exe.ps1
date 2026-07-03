$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = "$Root\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "仮想環境が見つかりません。setup_env.ps1 を先に実行してください。"
    exit 1
}

& $Python -m PyInstaller --noconfirm --onefile --windowed --add-data "$Root/app/web;app/web" --name "MRI Workbench" "$Root\app\gui\desktop.py"

Write-Host "Built: dist\MRI Workbench.exe" -ForegroundColor Green
