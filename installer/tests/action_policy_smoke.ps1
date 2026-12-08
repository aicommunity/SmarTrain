param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$ScratchDirectory
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $SetupPath -PathType Leaf)) { throw "Setup EXE not found: $SetupPath" }
New-Item -ItemType Directory -Force -Path $ScratchDirectory | Out-Null
$root = Join-Path (Resolve-Path -LiteralPath $ScratchDirectory).Path ('action policy & 100% ' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $root | Out-Null

$program = Join-Path $root 'new install target'
$log = Join-Path $root 'setup log.txt'
$argumentsFile = Join-Path $root 'arguments.json'
$reportFile = Join-Path $root 'report.json'
$arguments = @('/quiet', '/action=repair', ('/dir=' + $program), ('/log=' + $log), '/noarp')
[System.IO.File]::WriteAllText($argumentsFile, (ConvertTo-Json -InputObject $arguments -Depth 3), [System.Text.UTF8Encoding]::new($true))

$runner = Join-Path $PSScriptRoot 'run_setup_smoke.ps1'
& (Join-Path $PSHOME 'powershell.exe') -NoProfile -ExecutionPolicy Bypass -File $runner `
    -SetupPath $SetupPath -ArgumentsFile $argumentsFile -ReportFile $reportFile
$runnerExit = $LASTEXITCODE
if (-not (Test-Path -LiteralPath $reportFile -PathType Leaf)) { throw "Setup smoke report was not created (runner exit $runnerExit)." }
$result = Get-Content -LiteralPath $reportFile -Raw | ConvertFrom-Json
if ($result.exit_code -ne 1 -or (Test-Path -LiteralPath (Join-Path $program 'install.json'))) {
    throw "Repair without an installed SmarTrain must fail before installation. Setup exit: $($result.exit_code)."
}
$logText = Get-Content -LiteralPath $log -Raw
if ($logText -notmatch 'требует существующую установку|разрешено только для найденной установки') {
    throw 'The setup log does not explain why repair was rejected.'
}

Write-Output 'PASS: repair without an existing installation is rejected before creating a runtime.'
Write-Output "Report: $reportFile"
