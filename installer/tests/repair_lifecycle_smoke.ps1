param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$FullBundleDirectory,
    [Parameter(Mandatory = $true)][string]$ScratchDirectory,
    [Parameter(Mandatory = $true)][string]$BasePython,
    [int]$TimeoutSeconds = 5400
)

$ErrorActionPreference = 'Stop'
foreach ($file in @($SetupPath, $BasePython)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "File not found: $file" }
}
if (-not (Test-Path -LiteralPath $FullBundleDirectory -PathType Container)) { throw "Full bundle directory not found: $FullBundleDirectory" }
if (-not (Test-Path -LiteralPath $ScratchDirectory -PathType Container)) {
    New-Item -ItemType Directory -Force -Path $ScratchDirectory | Out-Null
}
$FullBundleDirectory = (Resolve-Path -LiteralPath $FullBundleDirectory).Path
$root = Join-Path (Resolve-Path -LiteralPath $ScratchDirectory).Path ('r' + [Guid]::NewGuid().ToString('N').Substring(0, 12))
New-Item -ItemType Directory -Path $root | Out-Null

$program = Join-Path $root 'Program'
$userData = Join-Path $root 'User Data'
$startMenu = Join-Path $root 'Start Menu'
$workspaceSentinel = Join-Path (Join-Path $userData 'Workspace') 'repair-sentinel.bin'
$learnSentinel = Join-Path (Join-Path $userData 'Learn') 'repair-sentinel.bin'
$setupLog = Join-Path $root 'setup.log'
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
    $commonArgs = @('/quiet', '/mode=existing', ('/python=' + $BasePython), '/compute=cpu',
        ('/dir=' + $program), ('/user=' + $userData), ('/startmenu=' + $startMenu),
        ('/source=' + $FullBundleDirectory), ('/log=' + $setupLog), '/noarp',
        '/desktop-main=0', '/desktop-learn=0')
    Invoke-SetupStep 'install' $commonArgs 0
    $installJson = Join-Path $program 'install.json'
    if (-not (Test-Path -LiteralPath $installJson -PathType Leaf)) { throw 'Install did not create install.json.' }
    $installed = Get-Content -LiteralPath $installJson -Raw | ConvertFrom-Json
    if ($installed.user_dir -ne $userData -or $installed.compute_profile -ne 'cpu') {
        throw 'Install record did not keep the requested data root and CPU profile.'
    }

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $workspaceSentinel) | Out-Null
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $learnSentinel) | Out-Null
    $sentinelBytes = [byte[]](0, 1, 2, 13, 10, 128, 255)
    [System.IO.File]::WriteAllBytes($workspaceSentinel, $sentinelBytes)
    [System.IO.File]::WriteAllBytes($learnSentinel, $sentinelBytes)
    $workspaceHash = Get-Sha256 $workspaceSentinel
    $learnHash = Get-Sha256 $learnSentinel
    $oldRuntime = [string]$installed.active_runtime

    $repairArgs = @('/quiet', '/action=repair', '/mode=existing', ('/python=' + $BasePython),
        '/compute=auto', ('/dir=' + $program), ('/source=' + $FullBundleDirectory),
        ('/log=' + $setupLog), '/noarp')
    Invoke-SetupStep 'repair' $repairArgs 0
    $repaired = Get-Content -LiteralPath $installJson -Raw | ConvertFrom-Json
    if ([string]::IsNullOrWhiteSpace([string]$repaired.active_runtime) -or $repaired.active_runtime -eq $oldRuntime) {
        throw 'Repair did not activate a newly validated runtime.'
    }
    if ((Get-Sha256 $workspaceSentinel) -ne $workspaceHash -or (Get-Sha256 $learnSentinel) -ne $learnHash) {
        throw 'Repair changed a Workspace or Learn sentinel.'
    }
    if (Test-Path -LiteralPath (Join-Path (Join-Path $program 'r') $oldRuntime)) { throw 'Repair left the old unused runtime behind.' }

    Invoke-SetupStep 'uninstall' @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp', ('/log=' + $setupLog)) 0
    if (Test-Path -LiteralPath $program) { throw 'Uninstall left the program directory behind.' }
    if ((Get-Sha256 $workspaceSentinel) -ne $workspaceHash -or (Get-Sha256 $learnSentinel) -ne $learnHash) {
        throw 'Uninstall changed or removed a Workspace or Learn sentinel.'
    }

    $summary = [ordered]@{
        ok = $true
        profile = 'cpu'
        python_mode = 'existing'
        runtime_before_repair = $oldRuntime
        runtime_after_repair = [string]$repaired.active_runtime
        preserved = @(
            [ordered]@{ path = $workspaceSentinel; sha256 = $workspaceHash },
            [ordered]@{ path = $learnSentinel; sha256 = $learnHash }
        )
        steps = $steps.ToArray()
        completed_at = [DateTime]::UtcNow.ToString('o')
    }
    $summaryPath = Join-Path $root 'lifecycle-summary.json'
    $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    Write-Output 'PASS: CPU install, repair, and uninstall preserve Workspace and Learn bytes.'
    Write-Output "Summary: $summaryPath"
}
catch {
    if (Test-Path -LiteralPath (Join-Path $program 'install.json')) {
        try { Invoke-SetupStep 'cleanup' @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp') 0 } catch { }
    }
    throw
}
