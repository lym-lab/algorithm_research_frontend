[CmdletBinding()]
param([string]$Output = (Join-Path $PSScriptRoot 'evaluation/target_metric_fixtures'))

$ErrorActionPreference = 'Stop'
$labels = @('amber kite','velvet comet','misty meadow','purple ribbon',
            'ivory marble','golden candle','quiet harbor','violet feather')
$source = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot 'evaluation/corpus/manifest.json') | ConvertFrom-Json
if ($source.cases.Count -ne $labels.Count) { throw 'Unexpected source fixture count' }
$study = New-Item -ItemType Directory -Path $Output -ErrorAction Stop
$voice = New-Object -ComObject SAPI.SpVoice
$available = $voice.GetVoices('Name=Microsoft Zira Desktop')
if ($available.Count -ne 1) { throw 'Microsoft Zira Desktop voice was not found' }
$voice.Voice = $available.Item(0)
$voice.Rate = 0
$voice.Volume = 100
$records = for ($index = 0; $index -lt $labels.Count; $index++) {
    $case = $source.cases[$index]
    $spoken = $labels[$index]
    $file = $case.id + '-spoken.wav'
    $location = Join-Path $study.FullName $file
    $stream = New-Object -ComObject SAPI.SpFileStream
    $format = New-Object -ComObject SAPI.SpAudioFormat
    $format.Type = 18  # SAFT16kHz16BitMono.
    $stream.Format = $format
    $stream.Open($location, 3, $false)  # SSFMCreateForWrite.
    try {
        $voice.AudioOutputStream = $stream
        [void]$voice.Speak($spoken, 0)
    } finally {
        $stream.Close()
    }
    [ordered]@{id=$case.id; target=$spoken; spoken_wav=$file;
               sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $location).Hash.ToLowerInvariant()}
}
$manifest = [ordered]@{source='Original synthetic corpus and independently audible SAPI phrases';
                      tts_voice=$voice.Voice.GetDescription(); sample_rate_hz=16000; cases=@($records)}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $study.FullName 'manifest.json') -Encoding utf8
Write-Host ('Generated ' + $records.Count + ' fixed spoken controls.')
