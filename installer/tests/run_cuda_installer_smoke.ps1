param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$BundleDirectory,
    [Parameter(Mandatory = $true)][string]$PythonSmokePath,
    [Parameter(Mandatory = $true)][string]$TestRoot
)

$ErrorActionPreference = 'Stop'
foreach ($file in @($SetupPath, $PythonSmokePath)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required file not found: $file" }
}
if (-not (Test-Path -LiteralPath $BundleDirectory -PathType Container)) {
    throw "Full bundle directory not found: $BundleDirectory"
}
$SetupPath = (Resolve-Path -LiteralPath $SetupPath).Path
$BundleDirectory = (Resolve-Path -LiteralPath $BundleDirectory).Path
$PythonSmokePath = (Resolve-Path -LiteralPath $PythonSmokePath).Path
$TestRoot = [System.IO.Path]::GetFullPath($TestRoot)
$program = Join-Path $TestRoot 'Program'
$userData = Join-Path $TestRoot 'UserData'
$workspace = Join-Path $userData 'Workspace'
$learnRoot = Join-Path $userData 'Learn'
$startMenu = Join-Path $TestRoot 'StartMenu'
$setupLog = Join-Path $TestRoot 'setup.log'
$cudaLog = Join-Path $TestRoot 'cuda-smoke.log'
$cudaStderrLog = Join-Path $TestRoot 'cuda-smoke-stderr.log'
$uninstallLog = Join-Path $TestRoot 'uninstall.log'
$cudaReportPath = Join-Path $TestRoot 'cuda-runtime-report.json'
$validationEvidencePath = Join-Path $TestRoot 'runtime-validation.json'
$installEvidencePath = Join-Path $TestRoot 'install.json'
$summaryPath = Join-Path $TestRoot 'summary.json'
$sentinelBytes = [byte[]](9, 0, 1, 128, 255)
$workspaceSentinel = Join-Path $workspace 'cuda-smoke-sentinel.bin'
$learnSentinel = Join-Path $learnRoot 'cuda-smoke-sentinel.bin'
$workspaceHashBefore = $null
$learnHashBefore = $null
$installExit = $null
$uninstallExit = $null
$record = $null
$failure = $null
$settingsFile = Join-Path ([Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)) `
    'SmarTrain\ultralytics\Ultralytics\settings.json'
$settingsExistedBefore = Test-Path -LiteralPath $settingsFile -PathType Leaf
$settingsHashAfter = $null

New-Item -ItemType Directory -Force -Path $workspace,$learnRoot | Out-Null
[System.IO.File]::WriteAllBytes($workspaceSentinel, $sentinelBytes)
[System.IO.File]::WriteAllBytes($learnSentinel, $sentinelBytes)
$workspaceHashBefore = (Get-FileHash -LiteralPath $workspaceSentinel -Algorithm SHA256).Hash.ToLowerInvariant()
$learnHashBefore = (Get-FileHash -LiteralPath $learnSentinel -Algorithm SHA256).Hash.ToLowerInvariant()

try {
    $installArgs = @('/quiet', '/mode=own', '/compute=cuda', ('/dir=' + $program), ('/user=' + $userData),
        ('/startmenu=' + $startMenu), ('/source=' + $BundleDirectory), ('/log=' + $setupLog), '/noarp',
        '/desktop-main=0', '/desktop-learn=0')
    $setup = Start-Process -FilePath $SetupPath -ArgumentList $installArgs -Wait -PassThru -WindowStyle Hidden
    $installExit = $setup.ExitCode
    if ($installExit -ne 0) { throw "CUDA install exited with code $installExit. See $setupLog" }
    $downloadVerb = -join @([char]0x421, [char]0x43A, [char]0x430, [char]0x447,
        [char]0x438, [char]0x432, [char]0x430, [char]0x44E)
    $downloadPattern = '^\d{2}:\d{2}:\d{2}\s+' + [regex]::Escape($downloadVerb) + '\s+https?://'
    if (Select-String -LiteralPath $setupLog -Pattern $downloadPattern -Quiet) {
        throw 'Full CUDA install unexpectedly downloaded from a network source.'
    }

    $installJson = Join-Path $program 'install.json'
    if (-not (Test-Path -LiteralPath $installJson -PathType Leaf)) { throw 'CUDA install.json was not created.' }
    $record = [System.IO.File]::ReadAllText($installJson, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    Copy-Item -LiteralPath $installJson -Destination $installEvidencePath -Force
    if ($record.compute_profile -ne 'cuda' -or $record.python_mode -ne 'own') {
        throw 'Installer did not activate its own CUDA runtime.'
    }
    if ($settingsExistedBefore -eq $false -and (Test-Path -LiteralPath $settingsFile -PathType Leaf)) {
        $settingsHashAfter = (Get-FileHash -LiteralPath $settingsFile -Algorithm SHA256).Hash.ToLowerInvariant()
    }

    $runtimeValidationPath = Join-Path $record.runtime_dir 'runtime-validation.json'
    $validation = [System.IO.File]::ReadAllText($runtimeValidationPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    Copy-Item -LiteralPath $runtimeValidationPath -Destination $validationEvidencePath -Force
    if (-not $validation.ok) { throw 'CUDA runtime validation failed.' }
    $cudaCheck = $validation.checks | Where-Object { $_.name -eq 'cuda_tensor_and_convolution' } | Select-Object -First 1
    $modelCheck = $validation.checks | Where-Object { $_.name -eq 'bundled_model_predict' } | Select-Object -First 1
    if (-not $cudaCheck -or -not $cudaCheck.ok -or -not $modelCheck -or -not $modelCheck.ok) {
        throw 'CUDA tensor/convolution or bundled model prediction check failed.'
    }

    $env:YOLO_CONFIG_DIR = Join-Path $TestRoot 'YoloConfig'
    $env:YOLO_AUTOINSTALL = 'False'
    $env:SMARTRAIN_RUNTIME_MANIFEST = Join-Path $record.runtime_dir 'runtime-manifest.json'
    $pythonArgs = @('-E', '-X', 'utf8', '-s', $PythonSmokePath,
        '--runtime-manifest', $env:SMARTRAIN_RUNTIME_MANIFEST,
        '--work-root', (Join-Path $TestRoot 'cuda-work'), '--report', $cudaReportPath)
    $cuda = Start-Process -FilePath $record.python_exe -ArgumentList $pythonArgs -Wait -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $cudaLog -RedirectStandardError $cudaStderrLog
    if ($cuda.ExitCode -ne 0) { throw "CUDA train/val/predict smoke exited with code $($cuda.ExitCode). See $cudaReportPath and $cudaLog" }
    $cudaReport = [System.IO.File]::ReadAllText($cudaReportPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    if (-not $cudaReport.ok) { throw 'CUDA train/val/predict smoke report did not pass.' }
}
catch {
    $failure = $_.Exception.Message
}
finally {
    if (Test-Path -LiteralPath (Join-Path $program 'install.json') -PathType Leaf) {
        $uninstallArgs = @('/quiet', '/action=uninstall', ('/dir=' + $program), '/noarp', ('/log=' + $uninstallLog))
        try {
            $uninstall = Start-Process -FilePath $SetupPath -ArgumentList $uninstallArgs -Wait -PassThru -WindowStyle Hidden
            $uninstallExit = $uninstall.ExitCode
            if ($uninstallExit -ne 0 -and -not $failure) { $failure = "CUDA uninstall exited with code $uninstallExit." }
        }
        catch { if (-not $failure) { $failure = 'CUDA uninstall failed: ' + $_.Exception.Message } }
    }
    if ($settingsHashAfter -and (Test-Path -LiteralPath $settingsFile -PathType Leaf)) {
        $settingsHashNow = (Get-FileHash -LiteralPath $settingsFile -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($settingsHashNow -eq $settingsHashAfter) {
            Remove-Item -LiteralPath $settingsFile -Force
        }
    }
}

$preserved = $false
if ((Test-Path -LiteralPath $workspaceSentinel -PathType Leaf) -and (Test-Path -LiteralPath $learnSentinel -PathType Leaf)) {
    $workspaceHashAfter = (Get-FileHash -LiteralPath $workspaceSentinel -Algorithm SHA256).Hash.ToLowerInvariant()
    $learnHashAfter = (Get-FileHash -LiteralPath $learnSentinel -Algorithm SHA256).Hash.ToLowerInvariant()
    $preserved = $workspaceHashAfter -eq $workspaceHashBefore -and $learnHashAfter -eq $learnHashBefore
}
$programRemoved = -not (Test-Path -LiteralPath $program)
$summary = [ordered]@{
    schema_version = 1
    ok = [string]::IsNullOrWhiteSpace($failure) -and $installExit -eq 0 -and $uninstallExit -eq 0 -and $preserved -and $programRemoved
    host = $env:COMPUTERNAME
    compute_profile = if ($record) { $record.compute_profile } else { 'unknown' }
    install_exit_code = $installExit
    runtime_validation_file = if (Test-Path -LiteralPath $validationEvidencePath) { $validationEvidencePath } else { $null }
    runtime_validation = if (Test-Path -LiteralPath $validationEvidencePath) {
        [System.IO.File]::ReadAllText($validationEvidencePath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    } else { $null }
    install_record_file = if (Test-Path -LiteralPath $installEvidencePath) { $installEvidencePath } else { $null }
    cuda_train_val_predict = if (Test-Path -LiteralPath $cudaReportPath) {
        [System.IO.File]::ReadAllText($cudaReportPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
    } else { $null }
    uninstall_exit_code = $uninstallExit
    user_data_preserved = $preserved
    program_files_removed = $programRemoved
    preexisting_smartrain_settings = $settingsExistedBefore
    failure = $failure
    logs = @{ setup = $setupLog; cuda_stdout = $cudaLog; cuda_stderr = $cudaStderrLog; uninstall = $uninstallLog }
}
[System.IO.File]::WriteAllText($summaryPath, ($summary | ConvertTo-Json -Depth 12), [System.Text.UTF8Encoding]::new($false))
Write-Output ($summary | ConvertTo-Json -Depth 12)
if (-not $summary.ok) { exit 1 }
