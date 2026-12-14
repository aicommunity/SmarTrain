param(
    [Parameter(Mandatory=$true)][string]$SetupPath,
    [Parameter(Mandatory=$true)][string]$ScratchDirectory,
    [switch]$PolicyOnly
)
$ErrorActionPreference = 'Stop'
$assembly = [Reflection.Assembly]::LoadFile((Resolve-Path -LiteralPath $SetupPath).Path)
$engine = $assembly.GetType('SmarTrain.Setup.Engine')
$flags = [Reflection.BindingFlags]'Static,NonPublic'
$policy = $engine.GetMethod('VCRedistMeetsMinimum', $flags)
$cases = @(
    @($true,'v14.44.35211.0',$true),
    @($true,'14.50.35719.0',$true),
    @($true,'14.42.34433.0',$false),
    @($false,'14.50.35719.0',$false),
    @($true,'invalid',$false)
)
foreach ($case in $cases) {
    $actual = $policy.Invoke($null, [object[]]@([bool]$case[0],[string]$case[1]))
    if ($actual -ne $case[2]) { throw "Wrong prerequisite decision: $case" }
}
$installed = $engine.GetMethod('HasVCRedist', $flags).Invoke($null, [object[]]@($null))
Write-Output "Policy cases passed; host x64 Runtime sufficient: $installed"
if ($PolicyOnly) { exit 0 }
$payloadType = $assembly.GetType('SmarTrain.Setup.Payload')
$payload = [Activator]::CreateInstance($payloadType,$true)
$artifacts = $payloadType.GetMethod('ArtifactsFor').Invoke($payload,[object[]]@('cpu'))
$artifact = @($artifacts | Where-Object { $_.Kind -eq 'prerequisite' })[0]
if (-not $artifact.EmbeddedEntry) { throw 'VC redist is not embedded in Lite' }
# Only extract the embedded bytes: no download, global cache, UAC, or runtime installation.
$root = [IO.Path]::GetFullPath($ScratchDirectory)
$target = Join-Path $root ('redist-' + [guid]::NewGuid().ToString('N') + '.exe')
New-Item -ItemType Directory -Force -Path $root | Out-Null
$payloadType.GetMethod('ExtractEmbeddedArtifact').Invoke($payload,[object[]]@($artifact.PSObject.BaseObject,[string]$target,[Threading.CancellationToken]::None)) | Out-Null
$hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne $artifact.Sha256 -or (Get-Item -LiteralPath $target).Length -ne $artifact.Size) { throw 'Extracted prerequisite differs from manifest' }
Write-Output "PASS: embedded prerequisite SHA256=$hash, bytes=$($artifact.Size); no network or installation needed"

# Verify the actual acquisition path uses embedded bytes before a wrong local EXE.
# This process-local override isolates the test from the user's installer cache.
$downloader = $assembly.GetType('SmarTrain.Setup.Downloader')
$downloader.GetField('CacheDir').SetValue($null,[string](Join-Path $root 'private-cache'))
$local = Join-Path $root ('wrong-source-' + [guid]::NewGuid().ToString('N'))
$stage = Join-Path $root ('stage-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $local | Out-Null
[IO.File]::WriteAllText((Join-Path $local $artifact.File),'unrelated redist version')
$sourceType = $assembly.GetType('SmarTrain.Setup.ArtifactSource')
$logger = [Action[string]]{param($message) Write-Host $message}
$source = $sourceType.GetConstructors()[0].Invoke([object[]]@($payload.PSObject.BaseObject,'http://127.0.0.1:1/unreachable',[string]$local,[Action[string]]$logger))
$acquired = $sourceType.GetMethod('Get').Invoke($source,[object[]]@($artifact.PSObject.BaseObject,[string]$stage,$null,[Threading.CancellationToken]::None))
if ((Get-FileHash -LiteralPath $acquired -Algorithm SHA256).Hash.ToLowerInvariant() -ne $artifact.Sha256) { throw 'Acquisition did not return embedded redist' }
Write-Output 'PASS: wrong local redist ignored; isolated cache filled from embedded payload without network'
