param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [switch]$ValidateOnly,

    [switch]$LiteOnly
)

$ErrorActionPreference = "Stop"

if ($Tag -notmatch '^0\.\d+\.\d+$') {
    throw "Release tags must use the 0.x.y format; received '$Tag'."
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$distPath = Join-Path $repoRoot "installer/dist"
$checksumPath = Join-Path $distPath "SHA256SUMS.txt"

if (-not (Test-Path -LiteralPath $distPath -PathType Container)) {
    throw "Release directory not found: $distPath"
}
if (-not (Test-Path -LiteralPath $checksumPath -PathType Leaf)) {
    throw "Checksum manifest not found: $checksumPath"
}

$liteInstallerName = "SmarTrainSetup-$Tag-x64-lite.exe"
$installerNames = if ($LiteOnly) {
    @($liteInstallerName)
} else {
    @("SmarTrainSetup-$Tag-x64-full.exe", $liteInstallerName)
}
$mirrorDirectory = Join-Path $distPath "mirror"
if (-not $LiteOnly -and -not (Test-Path -LiteralPath $mirrorDirectory -PathType Container)) {
    throw "Release mirror directory not found: $mirrorDirectory"
}
$hashEntries = @{}
$mirrorNames = New-Object 'System.Collections.Generic.List[string]'
$distFullPath = [IO.Path]::GetFullPath($distPath).TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar

foreach ($line in Get-Content -LiteralPath $checksumPath) {
    if ([string]::IsNullOrWhiteSpace($line)) {
        continue
    }
    if ($line -notmatch '^([0-9a-fA-F]{64})\s+(.+)$') {
        throw "Invalid checksum entry: $line"
    }

    $expectedHash = $Matches[1].ToLowerInvariant()
    $relativePath = $Matches[2].Replace('\', '/')
    if ($LiteOnly -and $relativePath -ne $liteInstallerName) {
        continue
    }
    if ($hashEntries.ContainsKey($relativePath)) {
        throw "Duplicate checksum entry: $relativePath"
    }

    $candidatePath = Join-Path $distPath ($relativePath.Replace('/', [IO.Path]::DirectorySeparatorChar))
    $fullPath = [IO.Path]::GetFullPath($candidatePath)
    if (-not $fullPath.StartsWith($distFullPath, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Checksum path escapes the release directory: $relativePath"
    }
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        throw "File listed in SHA256SUMS.txt is missing: $relativePath"
    }

    $actualHash = (Get-FileHash -LiteralPath $fullPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw "SHA-256 mismatch for $relativePath"
    }
    $hashEntries[$relativePath] = $expectedHash
    if ($relativePath.StartsWith("mirror/", [StringComparison]::OrdinalIgnoreCase)) {
        $mirrorNames.Add($relativePath.Substring(7))
    }
}

if (-not $LiteOnly -and $mirrorNames.Count -eq 0) {
    throw "No mirror parts are listed in $checksumPath"
}

if (-not $LiteOnly) {
    $actualMirrorNames = @(
        Get-ChildItem -LiteralPath $mirrorDirectory -File | ForEach-Object Name
    )
    $mirrorDifference = @(
        Compare-Object ($mirrorNames | Sort-Object) ($actualMirrorNames | Sort-Object)
    )
    if ($mirrorDifference.Count -gt 0) {
        throw "Mirror files do not match $checksumPath`: $($mirrorDifference | Out-String)"
    }

    foreach ($mirrorName in $mirrorNames) {
        $fullPart = Join-Path $distPath $mirrorName
        if (-not (Test-Path -LiteralPath $fullPart -PathType Leaf)) {
            throw "Full bundle part is missing next to the installer: $mirrorName"
        }
        $mirrorPart = Join-Path $mirrorDirectory $mirrorName
        $fullPartHash = (Get-FileHash -LiteralPath $fullPart -Algorithm SHA256).Hash.ToLowerInvariant()
        $mirrorPartHash = (Get-FileHash -LiteralPath $mirrorPart -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($fullPartHash -ne $mirrorPartHash) {
            throw "Full bundle part differs from its release mirror asset: $mirrorName"
        }
    }
}

$expectedHashedPaths = if ($LiteOnly) {
    @($liteInstallerName)
} else {
    @($installerNames + ($mirrorNames | ForEach-Object { "mirror/$_" }))
}
foreach ($relativePath in $expectedHashedPaths) {
    if (-not $hashEntries.ContainsKey($relativePath)) {
        throw "Release file is missing from SHA256SUMS.txt: $relativePath"
    }
}
$unexpectedPaths = @($hashEntries.Keys | Where-Object { $_ -notin $expectedHashedPaths })
if ($unexpectedPaths.Count -gt 0) {
    throw "SHA256SUMS.txt contains files that are not uploaded: $($unexpectedPaths -join ', ')"
}

$releaseAssets = if ($LiteOnly) {
    @((Join-Path $distPath $liteInstallerName))
} else {
    @(
        $installerNames | ForEach-Object { Join-Path $distPath $_ }
        Join-Path $distPath "SHA256SUMS.txt"
        $mirrorNames | ForEach-Object { Join-Path $mirrorDirectory $_ }
    )
}

Write-Output "Validated $($releaseAssets.Count) release assets for $Tag; every checksum matches."
if ($ValidateOnly) {
    return
}

$buildReportPath = Join-Path $distPath "build-report.json"
if (-not (Test-Path -LiteralPath $buildReportPath -PathType Leaf)) {
    throw "Build report not found: $buildReportPath"
}
$buildReport = Get-Content -LiteralPath $buildReportPath -Raw | ConvertFrom-Json
if ([string]$buildReport.version -ne $Tag) {
    throw "Build report version '$($buildReport.version)' does not match release tag '$Tag'."
}
if ([bool]$buildReport.dirty) {
    throw "Refusing to publish a dirty build: $($buildReport.build_id)"
}

$currentCommit = (& git -C $repoRoot rev-parse --verify --short=12 HEAD 2>$null).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($currentCommit)) {
    throw "Could not determine the current source commit in $repoRoot"
}
$expectedBuildId = "g$currentCommit"
if ([string]$buildReport.build_id -ne $expectedBuildId) {
    throw "Build ID '$($buildReport.build_id)' does not match current commit '$expectedBuildId'. Rebuild from the release commit."
}
$workingTree = (& git -C $repoRoot status --porcelain --untracked-files=normal)
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect the source working tree in $repoRoot"
}
if (-not [string]::IsNullOrWhiteSpace(($workingTree -join "`n"))) {
    throw "Refusing to publish with a dirty source working tree. Commit or revert source changes, then rebuild."
}

$remoteTagRefs = @(& git -C $repoRoot ls-remote --tags origin "refs/tags/$Tag" "refs/tags/${Tag}^{}")
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect remote tag '$Tag' on origin."
}
$remoteTagCommit = $null
foreach ($line in $remoteTagRefs) {
    $fields = $line -split '\s+'
    if ($fields.Count -lt 2) {
        continue
    }
    if ($fields[1] -eq "refs/tags/${Tag}^{}") {
        $remoteTagCommit = $fields[0]
        break
    }
    if ($fields[1] -eq "refs/tags/$Tag") {
        $remoteTagCommit = $fields[0]
    }
}
if ($remoteTagCommit -and -not $remoteTagCommit.StartsWith($currentCommit, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Remote tag '$Tag' points to $remoteTagCommit, not current commit $currentCommit; refusing to overwrite its release."
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI (gh) is required to publish a release."
}
if ([string]::IsNullOrWhiteSpace($env:GITHUB_REPOSITORY)) {
    $originUrl = (& git -C $repoRoot config --get remote.origin.url 2>$null).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($originUrl)) {
        throw "GITHUB_REPOSITORY is unset and origin does not contain a GitHub repository URL."
    }
    $repositoryMatch = [regex]::Match($originUrl, '(?:github\.com[:/])(?<repository>[^/]+/[^/.]+)(?:\.git)?/?$')
    if (-not $repositoryMatch.Success) {
        throw "Could not identify owner/repository from origin URL '$originUrl'. Set GITHUB_REPOSITORY explicitly."
    }
    $env:GITHUB_REPOSITORY = $repositoryMatch.Groups['repository'].Value
}
if ([string]::IsNullOrWhiteSpace($env:GH_TOKEN)) {
    & gh auth status --hostname github.com *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Authenticate with 'gh auth login' or set GH_TOKEN in the release environment."
    }
}

$notesPath = Join-Path $repoRoot "docs/releases/$Tag.md"
if (Test-Path -LiteralPath $notesPath -PathType Leaf) {
    $releaseNotes = Get-Content -LiteralPath $notesPath -Raw
} else {
    $generatedJson = & gh api -X POST "repos/$env:GITHUB_REPOSITORY/releases/generate-notes" -f "tag_name=$Tag"
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub could not generate release notes for $Tag."
    }
    $generated = ($generatedJson -join "`n") | ConvertFrom-Json
    $releaseNotes = @"
## Установка

- **Windows 10/11, x64:** полный установщик работает без сети; Lite скачивает компоненты во время установки.
- **Linux:** установите пакет командой ``python3 -m pip install smartrain`` и запустите ``smartrain learn``.
- [Первый запуск](https://github.com/$env:GITHUB_REPOSITORY/blob/$Tag/docs/ru/learn/first-run.md) · [PyPI](https://pypi.org/project/smartrain/)

## Изменения

$($generated.body)
"@
}

$temporaryNotes = Join-Path ([IO.Path]::GetTempPath()) "smartrain-release-$Tag.md"
[IO.File]::WriteAllText($temporaryNotes, $releaseNotes, [Text.UTF8Encoding]::new($false))
$releaseTitle = if ($LiteOnly) { "SmarTrain $Tag — Lite installer" } else { "SmarTrain $Tag" }

$releaseTags = @(& gh release list --repo $env:GITHUB_REPOSITORY --limit 1000 --json tagName --jq '.[].tagName')
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect existing GitHub releases for $env:GITHUB_REPOSITORY."
}
$releaseExists = $releaseTags -contains $Tag
if ($releaseExists) {
    & gh release edit $Tag --title $releaseTitle --notes-file $temporaryNotes
    if ($LASTEXITCODE -ne 0) {
        throw "Could not update release metadata for $Tag."
    }
    $uploadArgs = @("release", "upload", $Tag) + $releaseAssets + @("--clobber")
    & gh @uploadArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Could not upload release assets for $Tag."
    }
} else {
    $createArgs = @("release", "create", $Tag, "--verify-tag",
        "--title", $releaseTitle, "--notes-file", $temporaryNotes) + $releaseAssets
    & gh @createArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create GitHub release $Tag."
    }
}

Write-Output "Published GitHub release $Tag with $($releaseAssets.Count) verified assets."
