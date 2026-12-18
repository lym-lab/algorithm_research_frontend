[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)][int]$Port = 8765,
    [string]$ModelDir
)

$ErrorActionPreference = 'Stop'
$python = $null
$prefix = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = 'py'
        $prefix = @('-3')
    }
}
if (-not $python) {
    $runtime = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' |
        Sort-Object Version -Descending | Select-Object -First 1
    if (-not $runtime) {
        throw 'Install Python 3.12 or newer before using this launcher.'
    }
    $python = Join-Path $runtime.InstallLocation 'dependencies/python/python.exe'
}
$requirements = @(Join-Path $PSScriptRoot 'requirements-web.txt')
$probe = 'import flask, waitress, cryptography'
if ($ModelDir) {
    $ModelDir = (Resolve-Path -LiteralPath $ModelDir).Path
    $requirements += Join-Path $PSScriptRoot 'requirements-asr.txt'
    $probe += ', faster_whisper'
}
$cacheDir = if ($ModelDir) { '.web-deps-asr' } else { '.web-deps' }
$deps = Join-Path $PSScriptRoot $cacheDir
$env:PYTHONPATH = $deps
& $python @prefix -c $probe 2>$null
if ($LASTEXITCODE -ne 0) {
    $pip = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir', '--target', $deps)
    foreach ($file in $requirements) { $pip += @('-r', $file) }
    & $python @prefix @pip
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$arguments = @((Join-Path $PSScriptRoot 'web_app.py'), '--port', $Port)
if ($ModelDir) { $arguments += @('--model-dir', $ModelDir) }
& $python @prefix @arguments
exit $LASTEXITCODE
