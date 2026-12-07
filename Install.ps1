[CmdletBinding()]
param([string]$AddInsDirectory = (Join-Path $env:APPDATA 'Autodesk\Autodesk Fusion 360\API\AddIns'))

$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'LighteningLattice'
if (-not (Test-Path -LiteralPath (Join-Path $source 'LighteningLattice.manifest'))) {
    throw 'Missing add-in files. Extract the complete ZIP before installing.'
}
$basePath = [System.IO.Path]::GetFullPath($AddInsDirectory)
$target = [System.IO.Path]::GetFullPath((Join-Path $basePath 'LighteningLattice'))
if ([System.IO.Path]::GetDirectoryName($target) -ne $basePath.TrimEnd('\')) {
    throw 'The installation target is outside the requested AddIns directory.'
}
New-Item -ItemType Directory -Path $basePath -Force | Out-Null
$backup = $null
if (Test-Path -LiteralPath $target) {
    $backupBase = [System.IO.Path]::GetFullPath((Join-Path $env:APPDATA 'LighteningLattice\backups'))
    New-Item -ItemType Directory -Path $backupBase -Force | Out-Null
    $backup = [System.IO.Path]::GetFullPath((Join-Path $backupBase ('LighteningLattice-' + (Get-Date -Format 'yyyyMMdd-HHmmss-ffff'))))
    if ([System.IO.Path]::GetDirectoryName($backup) -ne $backupBase) {
        throw 'The backup target is outside the backup directory.'
    }
    Move-Item -LiteralPath $target -Destination $backup
}
try {
    Copy-Item -LiteralPath $source -Destination $target -Recurse -Exclude '__pycache__','*.pyc'
} catch {
    if ($backup) {
        # Keep any partial installation for diagnosis; restore the old version.
        if (Test-Path -LiteralPath $target) {
            $failed = [System.IO.Path]::GetFullPath((Join-Path $backupBase ('failed-' + (Get-Date -Format 'yyyyMMdd-HHmmss-ffff'))))
            if ([System.IO.Path]::GetDirectoryName($failed) -ne $backupBase) {
                throw 'The recovery target is outside the backup directory.'
            }
            Move-Item -LiteralPath $target -Destination $failed
        }
        Move-Item -LiteralPath $backup -Destination $target
    }
    throw
}
Write-Output "Installed: $target"
if ($backup) { Write-Output "Previous version saved: $backup" }
Write-Output 'In Fusion: Utilities > Scripts and Add-Ins > Add-Ins > LighteningLattice > Run.'
Write-Output 'Enable Run on Startup. The command appears in Design > Solid > Lightening lattice.'
