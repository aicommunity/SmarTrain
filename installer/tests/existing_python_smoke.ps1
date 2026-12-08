param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$FullBundleDirectory,
    [Parameter(Mandatory = $true)][string]$BasePython,
    [Parameter(Mandatory = $true)][string]$ScratchDirectory,
    [int]$TimeoutSeconds = 5400
)

$ErrorActionPreference = 'Stop'
foreach ($file in @($SetupPath, $BasePython)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required file not found: $file" }
}
if (-not (Test-Path -LiteralPath $FullBundleDirectory -PathType Container)) {
    throw "Full bundle directory not found: $FullBundleDirectory"
}
if (-not (Test-Path -LiteralPath $ScratchDirectory -PathType Container)) {
    New-Item -ItemType Directory -Force -Path $ScratchDirectory | Out-Null
}
$SetupPath = (Resolve-Path -LiteralPath $SetupPath).Path
$FullBundleDirectory = (Resolve-Path -LiteralPath $FullBundleDirectory).Path
$BasePython = (Resolve-Path -LiteralPath $BasePython).Path
$ScratchDirectory = (Resolve-Path -LiteralPath $ScratchDirectory).Path
$root = Join-Path $ScratchDirectory ('e' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $root | Out-Null

$program = Join-Path $root 'Program'
$userData = Join-Path $root 'UserData'
$workspace = Join-Path $userData 'Workspace'
$learnRoot = Join-Path $userData 'Learn'
$startMenu = Join-Path $root 'StartMenu'
$setupLog = Join-Path $root 'setup.log'
$globalBeforePath = Join-Path $root 'global-packages-before.txt'
$globalAfterPath = Join-Path $root 'global-packages-after.txt'
$validationEvidencePath = Join-Path $root 'runtime-validation.json'
$summaryPath = Join-Path $root 'existing-python-summary.json'
$sentinel = [byte[]](3, 0, 7, 128, 254)
$workspaceSentinel = Join-Path $workspace 'existing-python-sentinel.bin'
$learnSentinel = Join-Path $learnRoot 'existing-python-sentinel.bin'
$steps = New-Object 'System.Collections.Generic.List[object]'

function Invoke-SetupStep([string]$name, [string[]]$setupArgs, [int]$expectedExit) {
    $argumentsFile = Join-Path $root ($name + '.arguments.json')
    $reportFile = Join-Path $root ($name + '.report.json')
    [System.IO.File]::WriteAllText($argumentsFile,
        (ConvertTo-Json -InputObject $setupArgs -Depth 4), [System.Text.UTF8Encoding]::new($true))
    $runner = Join-Path $PSScriptRoot 'run_setup_smoke.ps1'
    $powershell = Join-Path $PSHOME 'powershell.exe'
    & $powershell -NoProfile -ExecutionPolicy Bypass -File $runner -SetupPath $SetupPath `
        -ArgumentsFile $argumentsFile -ReportFile $reportFile -TimeoutSeconds $TimeoutSeconds
    $runnerExit = $LASTEXITCODE
    if ($runnerExit -ne 0 -or -not (Test-Path -LiteralPath $reportFile -PathType Leaf)) {
        throw "${name}: setup smoke runner failed with exit $runnerExit."
    }
    $result = [System.IO.File]::ReadAllText($reportFile, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    $steps.Add([pscustomobject]@{ name = $name; exit_code = $result.exit_code; report = $reportFile })
    if ($result.exit_code -ne $expectedExit) { throw "${name}: expected exit $expectedExit, got $($result.exit_code)." }
}

function Get-GlobalFreeze {
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $lines = & $BasePython -E -X utf8 -s -m pip freeze --all 2>$null
        $exitCode = $LASTEXITCODE
    }
    finally { $ErrorActionPreference = $previousPreference }
    if ($exitCode -ne 0) { throw "Global CPython pip freeze failed with code $exitCode." }
    return ($lines -join "`n") + "`n"
}

function Get-Sha256([string]$path) {
    return (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}

try {
    $before = Get-GlobalFreeze
    [System.IO.File]::WriteAllText($globalBeforePath, $before, [System.Text.UTF8Encoding]::new($false))
    New-Item -ItemType Directory -Force -Path $workspace,$learnRoot | Out-Null
    [System.IO.File]::WriteAllBytes($workspaceSentinel, $sentinel)
    [System.IO.File]::WriteAllBytes($learnSentinel, $sentinel)
    $workspaceHash = Get-Sha256 $workspaceSentinel
    $learnHash = Get-Sha256 $learnSentinel

    $installArgs = @('/quiet', '/mode=existing', ('/python=' + $BasePython), '/compute=cpu',
        ('/dir=' + $program), ('/user=' + $userData), ('/startmenu=' + $startMenu),
        ('/source=' + $FullBundleDirectory), ('/log=' + $setupLog), '/noarp',
        '/desktop-main=0', '/desktop-learn=0')
    Invoke-SetupStep -name 'install' -setupArgs $installArgs -expectedExit 0

    $installJson = Join-Path $program 'install.json'
    if (-not (Test-Path -LiteralPath $installJson -PathType Leaf)) { throw 'Existing-Python install.json was not created.' }
    $record = [System.IO.File]::ReadAllText($installJson, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    if ($record.python_mode -ne 'existing' -or $record.compute_profile -ne 'cpu') {
        throw 'Installer did not keep existing-Python CPU mode.'
    }
    if (-not [string]::Equals([System.IO.Path]::GetFullPath($record.base_python), $BasePython, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Install record did not preserve the selected base Python.'
    }
    if (-not $record.python_exe.StartsWith($program + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Installed interpreter is not inside the isolated SmarTrain environment.'
    }
    $venv = & $record.python_exe -E -X utf8 -s -c "import json,sys; print(json.dumps({'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix}))"
    if ($LASTEXITCODE -ne 0) { throw 'The installed venv Python did not start.' }
    $venvInfo = ($venv -join "`n") | ConvertFrom-Json
    if ([System.IO.Path]::GetFullPath($venvInfo.prefix) -eq [System.IO.Path]::GetFullPath($venvInfo.base_prefix)) {
        throw 'Installed Python is not isolated in a venv.'
    }
    $pipCheck = & $record.python_exe -E -X utf8 -s -m pip check 2>&1
    if ($LASTEXITCODE -ne 0) { throw ('Installed venv pip check failed: ' + ($pipCheck -join "`n")) }
    $cliHelp = & $record.python_exe -E -X utf8 -s -m smartrain --help 2>&1
    if ($LASTEXITCODE -ne 0 -or (($cliHelp | Out-String) -notmatch '(?i)usage|smartrain')) {
        throw 'SmarTrain CLI did not run in the existing-Python venv.'
    }

    $runtimePath = Join-Path $record.runtime_dir 'runtime-validation.json'
    $validation = [System.IO.File]::ReadAllText($runtimePath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    Copy-Item -LiteralPath $runtimePath -Destination $validationEvidencePath -Force
    if (-not $validation.ok) { throw 'Existing-Python runtime validation did not pass.' }
    $downloadVerb = -join @([char]0x421, [char]0x43A, [char]0x430, [char]0x447,
        [char]0x438, [char]0x432, [char]0x430, [char]0x44E)
    $downloadPattern = '^\d{2}:\d{2}:\d{2}\s+' + [regex]::Escape($downloadVerb) + '\s+https?://'
    if (Select-String -LiteralPath $setupLog -Pattern $downloadPattern -Quiet) {
        throw 'Full CPU install unexpectedly used a network source.'
    }
    $uninstallArgs = @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp', ('/log=' + $setupLog))
    Invoke-SetupStep -name 'uninstall' -setupArgs $uninstallArgs -expectedExit 0
    if (Test-Path -LiteralPath $program) { throw 'Uninstall left the temporary Program directory behind.' }
    if ((Get-Sha256 $workspaceSentinel) -ne $workspaceHash -or (Get-Sha256 $learnSentinel) -ne $learnHash) {
        throw 'Uninstall changed or removed user files.'
    }

    $after = Get-GlobalFreeze
    [System.IO.File]::WriteAllText($globalAfterPath, $after, [System.Text.UTF8Encoding]::new($false))
    if ($before -cne $after) { throw 'Global CPython packages changed during venv installation.' }
    $summary = [ordered]@{
        ok = $true
        installer = $SetupPath
        build_id = $record.build_id
        selected_base_python = $BasePython
        installed_python = $record.python_exe
        installed_prefix = $venvInfo.prefix
        base_prefix = $venvInfo.base_prefix
        global_packages_unchanged = $true
        global_freeze_before_sha256 = Get-Sha256 $globalBeforePath
        global_freeze_after_sha256 = Get-Sha256 $globalAfterPath
        runtime_validation = $validationEvidencePath
        user_data_preserved = $true
        program_files_removed = $true
        steps = $steps.ToArray()
    }
    [System.IO.File]::WriteAllText($summaryPath, ($summary | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
    Write-Output 'PASS: existing CPython stayed unchanged; SmarTrain used and removed its isolated venv.'
    Write-Output "Summary: $summaryPath"
}
catch {
    if (Test-Path -LiteralPath (Join-Path $program 'install.json')) {
        $cleanupArgs = @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp')
        try { Invoke-SetupStep 'cleanup' $cleanupArgs 0 } catch { Write-Warning ('Cleanup failed: ' + $_.Exception.Message) }
    }
    throw
}
