$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
$previous = $env:SG_LIVE
try {
    $env:SG_LIVE = '1'
    npm.cmd test
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed. Check the local service on port 8769.' }
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Build failed. Check npm install.' }
} finally {
    $env:SG_LIVE = $previous
    Pop-Location
}
