[CmdletBinding()]
param([switch]$Verify)

$ErrorActionPreference = 'Stop'
$entry = if ($Verify) { 'verify.py' } else { 'app.py' }
$projectFile = Join-Path $PSScriptRoot $entry

if (Get-Command py -ErrorAction SilentlyContinue) {
    $probe = 'import cryptography, tkinter; tkinter.Tcl()'
    & py -3 -c $probe 2>$null
    if ($LASTEXITCODE -eq 0) {
        & py -3 $projectFile
        exit $LASTEXITCODE
    }
}

$runtime = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' |
    Sort-Object Version -Descending | Select-Object -First 1
if (-not $runtime) {
    throw 'Install Python and run: py -m pip install -r requirements.txt'
}
$pythonDirectory = Join-Path $runtime.InstallLocation 'dependencies/python'
$bundledPython = Join-Path $pythonDirectory 'python.exe'
if (-not $Verify) {
    $tkCache = Join-Path $PSScriptRoot ".local-tk-$($runtime.Version)"
    New-Item -ItemType Directory -Force -Path $tkCache | Out-Null
    foreach ($component in @('tcl8.6', 'tk8.6')) {
        $source = Join-Path $pythonDirectory "tcl/$component"
        $destination = Join-Path $tkCache $component
        $entryFile = if ($component -eq 'tcl8.6') { 'init.tcl' } else { 'tk.tcl' }
        if (-not (Test-Path -LiteralPath (Join-Path $destination $entryFile))) {
            Copy-Item -LiteralPath $source -Destination $tkCache -Recurse -Force
        }
    }
    $env:TCL_LIBRARY = Join-Path $tkCache 'tcl8.6'
    $env:TK_LIBRARY = Join-Path $tkCache 'tk8.6'
}
& $bundledPython $projectFile
exit $LASTEXITCODE
