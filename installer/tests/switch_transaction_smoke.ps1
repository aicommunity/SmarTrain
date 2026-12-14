param(
    [Parameter(Mandatory=$true)][string]$SetupPath,
    [Parameter(Mandatory=$true)][string]$ScratchDirectory
)
$ErrorActionPreference = 'Stop'
$assembly = [Reflection.Assembly]::LoadFile((Resolve-Path -LiteralPath $SetupPath).Path)
$type = $assembly.GetType('SmarTrain.Setup.InstallSwitch')
$recordType = $assembly.GetType('SmarTrain.Setup.InstallRecord')
$root = [IO.Path]::GetFullPath($ScratchDirectory)
$testRoot = Join-Path $root ('switch-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $testRoot -Force | Out-Null
$arpName = 'SmarTrain.SwitchTest.' + [guid]::NewGuid().ToString('N')
$arpPath = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\' + $arpName
try {
    $results = @()
    foreach($mode in @('Rollback','Recover','Commit')) {
        $program = Join-Path $testRoot $mode
        New-Item -ItemType Directory -Path $program | Out-Null
        $file = Join-Path $program 'launcher.exe'
        $added = Join-Path $program 'added.lnk'
        [IO.File]::WriteAllText($file,'previous')
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($arpPath)
        $key.SetValue('DisplayName','previous')
        $key.Dispose()
        $record = [Activator]::CreateInstance($recordType,$true)
        $recordType.GetField('ArpKeyName').SetValue($record,$arpName)
        $transaction = $type.GetConstructor([type[]]@([string])).Invoke([object[]]@([string]$program))
        $type.GetMethod('TrackFile').Invoke($transaction,[object[]]@([string]$file)) | Out-Null
        $type.GetMethod('TrackFile').Invoke($transaction,[object[]]@([string]$added)) | Out-Null
        $type.GetMethod('TrackRegistry').Invoke($transaction,[object[]]@($record)) | Out-Null
        [IO.File]::WriteAllText($file,'new')
        [IO.File]::WriteAllText($added,'new shortcut')
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($arpPath)
        $key.SetValue('DisplayName','new')
        $key.Dispose()
        if($mode -eq 'Recover') {
            $type.GetMethod('Recover').Invoke($null,[object[]]@([string]$program)) | Out-Null
        } else {
            $type.GetMethod($mode).Invoke($transaction,[object[]]@()) | Out-Null
        }
        $expected = if($mode -eq 'Commit'){'new'}else{'previous'}
        if([IO.File]::ReadAllText($file) -ne $expected){throw "$mode failed to restore launcher"}
        if((Test-Path -LiteralPath $added) -ne ($mode -eq 'Commit')){throw "$mode failed to restore shortcut"}
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($arpPath)
        if($key.GetValue('DisplayName') -ne $expected){throw "$mode failed to restore ARP"}
        $key.Dispose()
        $results += @{ scenario=$mode; passed=$true }
    }
    $results | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $testRoot 'results.json') -Encoding UTF8
    $results | ConvertTo-Json
} finally {
    if(-not $arpName.StartsWith('SmarTrain.SwitchTest.')){throw 'Invalid test ARP key'}
    [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($arpPath,$false)
}
