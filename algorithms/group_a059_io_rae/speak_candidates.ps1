[CmdletBinding()]
param([Parameter(Mandatory)][string]$Folder, [switch]$LibriSpeech)
$ErrorActionPreference = 'Stop'
$folderPath = (Resolve-Path -LiteralPath $Folder).Path
$items = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $folderPath 'plan.json') | ConvertFrom-Json
$voice = New-Object -ComObject SAPI.SpVoice
$available = $voice.GetVoices('Name=Microsoft Zira Desktop')
if ($available.Count -ne 1) { throw 'Expected Microsoft Zira Desktop' }
$voice.Voice = $available.Item(0)
$voice.Rate = 0
$voice.Volume = 100
foreach ($item in $items) {
    $idPattern = if ($LibriSpeech) { '^[0-9]+-[0-9]+-[0-9]+$' } else { '^case-[0-9]{2}$' }
    if ($item.id -notmatch $idPattern -or $item.alias -notmatch '^[a-z]+ [a-z]+$') { throw 'Invalid fixture' }
    $stream = New-Object -ComObject SAPI.SpFileStream
    $format = New-Object -ComObject SAPI.SpAudioFormat
    $format.Type = if ($LibriSpeech) { 18 } else { 22 }
    $stream.Format = $format
    $stream.Open((Join-Path $folderPath ($item.id + '.wav')), 3, $false)
    try {
        $voice.AudioOutputStream = $stream
        [void]$voice.Speak($item.alias, 16)
    } finally {
        $stream.Close()
    }
}
