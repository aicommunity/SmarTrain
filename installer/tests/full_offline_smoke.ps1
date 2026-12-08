param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$FullBundleDirectory,
    [Parameter(Mandatory = $true)][string]$ScratchDirectory,
    [int]$TimeoutSeconds = 5400
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $SetupPath -PathType Leaf)) { throw "Setup EXE not found: $SetupPath" }
if (-not (Test-Path -LiteralPath $FullBundleDirectory -PathType Container)) { throw "Full bundle directory not found: $FullBundleDirectory" }
if (-not (Test-Path -LiteralPath $ScratchDirectory -PathType Container)) {
    New-Item -ItemType Directory -Force -Path $ScratchDirectory | Out-Null
}
$SetupPath = (Resolve-Path -LiteralPath $SetupPath).Path
$FullBundleDirectory = (Resolve-Path -LiteralPath $FullBundleDirectory).Path
$root = Join-Path (Resolve-Path -LiteralPath $ScratchDirectory).Path ('f' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $root | Out-Null

$program = Join-Path $root 'Program'
$userData = Join-Path $root 'User Data'
$startMenu = Join-Path $root 'Start Menu'
$workspace = Join-Path $userData 'Workspace'
$learnRoot = Join-Path $userData 'Learn'
$setupLog = Join-Path $root 'setup.log'
$installLogEvidence = Join-Path $root 'install.log'
$uninstallLog = Join-Path $root 'uninstall.log'
$distribution = if ([IO.Path]::GetFileNameWithoutExtension($SetupPath) -match '(?i)-lite$') { 'lite' } else { 'full' }
$runner = Join-Path $PSScriptRoot 'run_setup_smoke.ps1'
$powershell = Join-Path $PSHOME 'powershell.exe'
$steps = New-Object 'System.Collections.Generic.List[object]'

function Invoke-SetupStep([string]$name, [string[]]$setupArgs, [int]$expectedExit) {
    $argumentsFile = Join-Path $root ($name + '.arguments.json')
    $reportFile = Join-Path $root ($name + '.report.json')
    [System.IO.File]::WriteAllText($argumentsFile,
        (ConvertTo-Json -InputObject $setupArgs -Depth 3), [System.Text.UTF8Encoding]::new($true))
    & $powershell -NoProfile -ExecutionPolicy Bypass -File $runner `
        -SetupPath $SetupPath -ArgumentsFile $argumentsFile -ReportFile $reportFile -TimeoutSeconds $TimeoutSeconds
    $runnerExit = $LASTEXITCODE
    if (-not (Test-Path -LiteralPath $reportFile -PathType Leaf)) { throw "${name}: smoke runner failed with exit $runnerExit." }
    $result = Get-Content -LiteralPath $reportFile -Raw | ConvertFrom-Json
    $steps.Add([pscustomobject]@{ name = $name; exit_code = $result.exit_code; report = $reportFile })
    if ($result.exit_code -ne $expectedExit) { throw "${name}: expected exit $expectedExit, got $($result.exit_code)." }
}

function Get-Sha256([string]$path) {
    return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}

try {
    $installArgs = @('/quiet', '/mode=own', '/compute=cpu', ('/dir=' + $program),
        ('/user=' + $userData), ('/startmenu=' + $startMenu),
        ('/source=' + $FullBundleDirectory), ('/log=' + $setupLog), '/noarp',
        '/desktop-main=0', '/desktop-learn=0')
    Invoke-SetupStep -name 'install' -setupArgs $installArgs -expectedExit 0

    $installJson = Join-Path $program 'install.json'
    if (-not (Test-Path -LiteralPath $installJson -PathType Leaf)) { throw 'CPU bundle install did not create install.json.' }
    $installed = Get-Content -LiteralPath $installJson -Raw | ConvertFrom-Json
    $runtimeDir = [string]$installed.runtime_dir
    $python = [string]$installed.python_exe
    $runtimeManifest = Join-Path $runtimeDir 'runtime-manifest.json'
    $validationPath = Join-Path $runtimeDir 'runtime-validation.json'
    $validationEvidence = Join-Path $root 'runtime-validation.json'
    $installEvidence = Join-Path $root 'install.json'
    if ($installed.python_mode -ne 'own' -or $installed.compute_profile -ne 'cpu') {
        throw 'CPU bundle install did not keep the requested own-Python profile.'
    }
    if (-not $python.StartsWith($program + '\', [StringComparison]::OrdinalIgnoreCase) -or
        -not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Selected interpreter is not the installed portable Python.'
    }
    if (-not (Test-Path -LiteralPath $validationPath -PathType Leaf)) { throw 'Runtime validation report is missing.' }
    $validation = Get-Content -LiteralPath $validationPath -Raw | ConvertFrom-Json
    if (-not $validation.ok) { throw 'Installed CPU runtime validation did not pass.' }
    Copy-Item -LiteralPath $validationPath -Destination $validationEvidence
    Copy-Item -LiteralPath $installJson -Destination $installEvidence
    $docsDir = [string]$installed.docs_dir
    foreach ($relative in @('index.html', 'pdf\SmarTrain-User-Guide-ru.pdf', 'pdf\SmarTrain-Learn-ru.pdf')) {
        if (-not (Test-Path -LiteralPath (Join-Path $docsDir $relative) -PathType Leaf)) {
            throw "Installed documentation is incomplete: $relative"
        }
    }
    $shortcutsDir = Join-Path $startMenu 'SmarTrain'
    $shortcutCount = @(Get-ChildItem -LiteralPath $shortcutsDir -Filter '*.lnk' -File).Count
    if ($shortcutCount -ne 4) { throw "Expected four Start menu shortcuts, found $shortcutCount." }

    $help = & $python -E -X utf8 -s -m smartrain --help 2>&1
    if ($LASTEXITCODE -ne 0 -or (($help | Out-String) -notmatch '(?i)usage|smartrain')) {
        throw 'Installed Python could not run the SmarTrain CLI help.'
    }
    $scriptsDir = Join-Path (Split-Path -Parent $python) 'Scripts'
    $cli = Join-Path $scriptsDir 'smartrain.exe'
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw 'Installed smartrain.exe entry point is missing.' }
    $cliHelp = & $cli --help 2>&1
    if ($LASTEXITCODE -ne 0 -or (($cliHelp | Out-String) -notmatch '(?i)usage|smartrain')) {
        throw 'Installed smartrain.exe entry point did not run successfully.'
    }
    ($help | Out-String) | Set-Content -LiteralPath (Join-Path $root 'cli-help.txt') -Encoding UTF8
    ($cliHelp | Out-String) | Set-Content -LiteralPath (Join-Path $root 'smartrain-help.txt') -Encoding UTF8
    $pythonVersion = [string](& $python --version 2>&1)
    if ($LASTEXITCODE -ne 0) { throw 'The portable interpreter could not report its version.' }
    $learnReport = Join-Path $root 'learn-smoke.json'
    & $python -E -X utf8 -s (Join-Path $PSScriptRoot 'installed_learn_smoke.py') `
        --python $python --root $learnRoot --runtime-manifest $runtimeManifest --report $learnReport
    if ($LASTEXITCODE -ne 0) { throw 'Installed Learn launcher-ready HTTP smoke failed.' }

    New-Item -ItemType Directory -Force -Path $workspace,$learnRoot | Out-Null
    $sentinel = [byte[]](9, 0, 1, 128, 255)
    $workspaceSentinel = Join-Path $workspace 'full-offline-sentinel.bin'
    $learnSentinel = Join-Path $learnRoot 'full-offline-sentinel.bin'
    [System.IO.File]::WriteAllBytes($workspaceSentinel, $sentinel)
    [System.IO.File]::WriteAllBytes($learnSentinel, $sentinel)
    $workspaceHash = Get-Sha256 $workspaceSentinel
    $learnHash = Get-Sha256 $learnSentinel

    # Runtime validation captures the Ultralytics help URL in its diagnostic JSON.
    # Detect downloader log entries, not unrelated documentation links in that output.
    $downloadVerb = -join @([char]0x421, [char]0x43A, [char]0x430, [char]0x447,
        [char]0x438, [char]0x432, [char]0x430, [char]0x44E)
    $downloadPattern = '^\d{2}:\d{2}:\d{2}\s+' + [regex]::Escape($downloadVerb) + '\s+https?://'
    if (Select-String -LiteralPath $setupLog -Pattern $downloadPattern -Quiet) {
        throw 'CPU bundle install unexpectedly used a network source.'
    }
    Copy-Item -LiteralPath $setupLog -Destination $installLogEvidence -Force
    $uninstallArgs = @('/quiet', '/action=uninstall', ('/dir=' + $program),
        '/noarp', ('/log=' + $uninstallLog))
    Invoke-SetupStep -name 'uninstall' -setupArgs $uninstallArgs -expectedExit 0
    if (Test-Path -LiteralPath $program) { throw 'Uninstall left the program directory behind.' }
    if ((Get-Sha256 $workspaceSentinel) -ne $workspaceHash -or (Get-Sha256 $learnSentinel) -ne $learnHash) {
        throw 'Uninstall changed or removed user files.'
    }

    $summary = [ordered]@{
        ok = $true
        installer = $SetupPath
        distribution_type = $distribution
        profile = 'cpu'
        python_mode = 'own'
        python_version = $pythonVersion
        runtime_validation = $validationEvidence
        install_record = $installEvidence
        install_log = $installLogEvidence
        uninstall_log = $uninstallLog
        learn_http_report = $learnReport
        network_source_used = $false
        preserved = @(
            [ordered]@{ path = $workspaceSentinel; sha256 = $workspaceHash },
            [ordered]@{ path = $learnSentinel; sha256 = $learnHash }
        )
        steps = $steps.ToArray()
        completed_at = [DateTime]::UtcNow.ToString('o')
    }
    $summaryPath = Join-Path $root 'full-offline-summary.json'
    $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    Write-Output "PASS: $distribution CPU bundle installed its own Python, ran CLI and Learn, and preserved user data on uninstall."
    Write-Output "Summary: $summaryPath"
}
catch {
    if (Test-Path -LiteralPath (Join-Path $program 'install.json')) {
        $cleanupArgs = @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp')
        try {
            Invoke-SetupStep 'cleanup' $cleanupArgs 0
        }
        catch {
            Write-Warning ('Cleanup failed: ' + $_.Exception.Message)
        }
    }
    throw
}
