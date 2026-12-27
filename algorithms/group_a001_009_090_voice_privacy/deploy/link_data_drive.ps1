# 把 checkpoints/ 与 data/src/ 搬到 D 盘，并用目录联接接回仓库（PowerShell）
# 用法：powershell -ExecutionPolicy Bypass -File deploy/link_data_drive.ps1
#       powershell -ExecutionPolicy Bypass -File deploy/link_data_drive.ps1 -Drive D
param([string]$Drive = "D")

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Store = "${Drive}:\e2e-data"

Write-Host "==> 目标存储：$Store"
New-Item -ItemType Directory -Force -Path "$Store\checkpoints" | Out-Null
New-Item -ItemType Directory -Force -Path "$Store\data-src"    | Out-Null

function Move-Asset($local, $remote, $label) {
    if (-not (Test-Path $local)) { Write-Host "  跳过 $label（本地不存在）"; return }
    $item = Get-Item $local -Force
    if ($item.LinkType -eq "Junction") { Write-Host "  $label 已经是 junction，跳过"; return }
    Write-Host "  搬迁 $label ..."
    robocopy $local $remote /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -gt 7) { throw "robocopy $label 失败 rc=$LASTEXITCODE" }
    $a = (Get-ChildItem $local -Recurse -File | Measure-Object Length -Sum).Sum
    $b = (Get-ChildItem $remote -Recurse -File | Measure-Object Length -Sum).Sum
    if ([math]::Abs($a - $b) -gt 1MB) { throw "$label 校验不一致 ($a vs $b)" }
    Remove-Item $local -Recurse -Force
    cmd /c mklink /J "$local" "$remote" | Out-Null
    Write-Host "    junction: $local -> $remote"
}

Move-Asset (Join-Path $Root "checkpoints") "$Store\checkpoints" "checkpoints"
Move-Asset (Join-Path $Root "data\src")    "$Store\data-src"    "data/src"

Write-Host "==> 校验权重"
& (Join-Path $Root ".py310\python.exe") (Join-Path $Root "tools\check_weights.py")
Write-Host "==> 完成。可写缓存仍在 .cache/（HF hub / whisper / UFP），不要搬到只读卷。"
