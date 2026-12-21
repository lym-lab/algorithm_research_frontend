param(
    [Parameter(Mandatory)][string]$Server,
    [Parameter(Mandatory)][string]$User,
    [Parameter(Mandatory)][string]$KeyFile,
    [ValidateRange(1024,65535)][int]$LocalPort = 18046
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $KeyFile -PathType Leaf)) { throw 'SSH key file missing.' }
if ($Server -notmatch '^[a-zA-Z0-9][a-zA-Z0-9.-]*$' -or $User -notmatch '^[a-zA-Z_][a-zA-Z0-9_-]*$') { throw 'Invalid SSH host or user.' }
Write-Host "With the tunnel running, open http://127.0.0.1:$LocalPort . Press Ctrl+C to close."
& ssh.exe -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o KexAlgorithms=curve25519-sha256 -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -i $KeyFile -N -L "127.0.0.1:${LocalPort}:127.0.0.1:8000" "$User@$Server"
exit $LASTEXITCODE