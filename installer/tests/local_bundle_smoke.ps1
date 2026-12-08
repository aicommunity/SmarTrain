param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$FullBundleDirectory,
    [Parameter(Mandatory = $true)][string]$ScratchDirectory
)

$ErrorActionPreference = 'Stop'
$assembly = [System.Reflection.Assembly]::LoadFrom((Resolve-Path -LiteralPath $SetupPath).Path)
$payloadType = $assembly.GetType('SmarTrain.Setup.Payload', $true)
$payload = [Activator]::CreateInstance($payloadType, $true)
$artifacts = $payloadType.GetMethod('ArtifactsFor').Invoke($payload, @('cpu'))
$artifact = $artifacts | Where-Object { $_.Kind -eq 'wheel' -and $_.File -like 'smartrain-*' } | Select-Object -First 1
if (-not $artifact) { throw 'The Lite manifest has no SmarTrain wheel.' }
$artifact = $artifact.PSObject.BaseObject

$cacheRoot = [string]$assembly.GetType('SmarTrain.Setup.Downloader', $true).GetField('CacheDir').GetValue($null)
$backupRoot = Join-Path $ScratchDirectory ('local-bundle-cache-backup-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
$moves = @()

foreach ($part in $artifact.MirrorParts) {
    $original = Join-Path (Join-Path (Join-Path (Join-Path $cacheRoot 'parts') $part.Sha256.Substring(0, 2)) $part.Sha256) $part.File
    $backup = Join-Path $backupRoot ('part-' + $part.File)
    $hadOriginal = Test-Path -LiteralPath $original
    if ($hadOriginal) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $backup) | Out-Null
        Move-Item -LiteralPath $original -Destination $backup
    }
    $moves += [pscustomobject]@{ Original = $original; Backup = $backup; HadOriginal = $hadOriginal }
}

$artifactCache = Join-Path (Join-Path (Join-Path $cacheRoot $artifact.Sha256.Substring(0, 2)) $artifact.Sha256) $artifact.File
$artifactBackup = Join-Path $backupRoot ('artifact-' + $artifact.File)
$hadArtifact = Test-Path -LiteralPath $artifactCache
if ($hadArtifact) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $artifactBackup) | Out-Null
    Move-Item -LiteralPath $artifactCache -Destination $artifactBackup
}

$destination = Join-Path $ScratchDirectory ('local-bundle-artifact-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$logLines = [System.Collections.Generic.List[string]]::new()
$logger = [Action[string]]{ param($line) $logLines.Add($line) }
try {
    $sourceType = $assembly.GetType('SmarTrain.Setup.ArtifactSource', $true)
    $constructor = $sourceType.GetConstructors([System.Reflection.BindingFlags]'Instance,Public,NonPublic') |
        Where-Object { $_.GetParameters().Count -eq 4 } | Select-Object -First 1
    if (-not $constructor) { throw 'ArtifactSource constructor was not found.' }
    $constructorArguments = [object[]]::new(4)
    $constructorArguments[0] = $payload.PSObject.BaseObject
    $constructorArguments[1] = $null
    $constructorArguments[2] = [string][System.IO.Path]::GetFullPath($FullBundleDirectory)
    $constructorArguments[3] = $logger.PSObject.BaseObject
    $source = $constructor.Invoke($constructorArguments)
    $get = $sourceType.GetMethod('Get', [System.Reflection.BindingFlags]'Instance,Public')
    if (-not $get) { throw 'ArtifactSource.Get method was not found.' }
    $getArguments = [object[]]::new(4)
    $getArguments[0] = $artifact
    $getArguments[1] = [string]$destination
    $getArguments[2] = $null
    $getArguments[3] = [Threading.CancellationToken]::None
    $result = [string]$get.Invoke($source, $getArguments)
    if (-not (Test-Path -LiteralPath $result -PathType Leaf)) { throw 'ArtifactSource did not return a reconstructed wheel.' }
    if (-not ($logLines -match 'Собираю .* из проверяемых локальных частей')) {
        throw "The Lite setup did not select local Full parts: $($logLines -join ' | ')"
    }
    [pscustomobject]@{
        ok = $true
        artifact = $artifact.File
        local_parts = @($artifact.MirrorParts).Count
        log = @($logLines)
        reconstructed_file = $result
        cache_backup = $backupRoot
    } | ConvertTo-Json -Depth 6
}
finally {
    # Restore pre-existing cache bytes. Any newly cached part is a verified copy
    # from the Full bundle and can safely remain in the user's installer cache.
    foreach ($item in $moves) {
        if ($item.HadOriginal -and (Test-Path -LiteralPath $item.Backup)) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $item.Original) | Out-Null
            Copy-Item -LiteralPath $item.Backup -Destination $item.Original -Force
        }
    }
    if ($hadArtifact -and (Test-Path -LiteralPath $artifactBackup)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $artifactCache) | Out-Null
        Copy-Item -LiteralPath $artifactBackup -Destination $artifactCache -Force
    }
}
