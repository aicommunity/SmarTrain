param(
    [Parameter(Mandatory = $true)][string]$SetupPath,
    [Parameter(Mandatory = $true)][string]$ArgumentsFile,
    [Parameter(Mandatory = $true)][string]$ReportFile,
    [int]$TimeoutSeconds = 5400
)

$ErrorActionPreference = 'Stop'

function Quote-WindowsArgument([string]$value) {
    if ($value.Length -gt 0 -and $value -notmatch '[\s"]') { return $value }
    $builder = [System.Text.StringBuilder]::new()
    [void]$builder.Append('"')
    $slashes = 0
    foreach ($character in $value.ToCharArray()) {
        if ($character -eq '\') { $slashes++; continue }
        if ($character -eq '"') {
            [void]$builder.Append([char]92, (2 * $slashes) + 1)
            [void]$builder.Append('"')
            $slashes = 0
            continue
        }
        if ($slashes -gt 0) { [void]$builder.Append([char]92, $slashes); $slashes = 0 }
        [void]$builder.Append($character)
    }
    if ($slashes -gt 0) { [void]$builder.Append([char]92, 2 * $slashes) }
    [void]$builder.Append('"')
    return $builder.ToString()
}

if (-not (Test-Path -LiteralPath $SetupPath -PathType Leaf)) { throw "Setup EXE not found: $SetupPath" }
$installerArguments = @(Get-Content -LiteralPath $ArgumentsFile -Raw | ConvertFrom-Json)
$psi = [System.Diagnostics.ProcessStartInfo]::new()
$psi.FileName = (Resolve-Path -LiteralPath $SetupPath).Path
$psi.Arguments = (($installerArguments | ForEach-Object { Quote-WindowsArgument ([string]$_) }) -join ' ')
$psi.WorkingDirectory = Split-Path -Parent $psi.FileName
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$process = [System.Diagnostics.Process]::Start($psi)
if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
    & "$env:SystemRoot\System32\taskkill.exe" /PID $process.Id /T /F | Out-Null
    [void]$process.WaitForExit(30000)
    throw "Setup exceeded timeout of $TimeoutSeconds seconds. PID $($process.Id) was stopped."
}

$result = [ordered]@{
    setup_path = $psi.FileName
    arguments = $installerArguments
    exit_code = $process.ExitCode
    finished_at = [DateTime]::UtcNow.ToString('o')
}
$reportDirectory = Split-Path -Parent $ReportFile
if ($reportDirectory) { New-Item -ItemType Directory -Force -Path $reportDirectory | Out-Null }
$result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $ReportFile -Encoding UTF8
Write-Output "SetupExit=$($process.ExitCode)"
Write-Output "Report=$ReportFile"
exit $process.ExitCode
