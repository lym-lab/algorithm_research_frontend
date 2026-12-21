param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$User,
    [Parameter(Mandatory)][string]$KeyFile
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $KeyFile -PathType Leaf)) { throw 'SSH key file missing.' }
if ($Server -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]*$' -or $User -notmatch '^[a-zA-Z_][a-zA-Z0-9_-]*$') { throw 'Invalid SSH host or user.' }
if (Get-NetTCPConnection -State Listen -LocalPort 18046 -ErrorAction SilentlyContinue) { throw 'Port 18046 in use. Inspect the existing listener first.' }
$key = (Resolve-Path -LiteralPath $KeyFile).Path
$sshArgs = @('-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519','-o','KexAlgorithms=curve25519-sha256','-o','IdentitiesOnly=yes','-o','ExitOnForwardFailure=yes','-o','BatchMode=yes','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','-i',('"' + $key + '"'),'-N','-L','127.0.0.1:18046:127.0.0.1:8000',"$User@$Server")
$process = Start-Process -FilePath ssh.exe -ArgumentList $sshArgs -PassThru -WindowStyle Hidden
try {
    $ready = $false
    for ($attempt=0; $attempt -lt 20; $attempt++) {
        if ($process.HasExited) { throw "SSH exited: $($process.ExitCode). Check known_hosts, key and security group." }
        try { $health = Invoke-RestMethod 'http://127.0.0.1:18046/readyz' -TimeoutSec 2; $ready = $health.cpu -eq 'ready' -and $health.frontend -eq $true } catch { }
        if ($ready) { break }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw 'Cloud service did not become ready through SSH.' }
    Start-Process 'http://127.0.0.1:18046'
    Read-Host 'Press Enter to close the SSH tunnel'
} finally {
    if (-not $process.HasExited) { Stop-Process -Id $process.Id }
}