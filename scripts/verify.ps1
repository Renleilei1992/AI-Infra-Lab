# Run from Windows PowerShell or PowerShell 7. No policy or machine changes.
[CmdletBinding()]
param(
    [ValidateSet('cpu', 'gpu')][string]$Device = 'gpu',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
function Invoke-LabDocker {
    param([string[]]$Arguments)
    & docker @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "docker $($Arguments -join ' ') failed (exit $LASTEXITCODE)."
    }
}
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $Device = $Device.ToLowerInvariant()
    Invoke-LabDocker -Arguments @('version')
    Invoke-LabDocker -Arguments @('compose', 'version')
    $os = Invoke-LabDocker -Arguments @('info', '--format', '{{.OSType}}')
    if ($os -ne 'linux') { throw 'Switch the Docker engine to Linux containers.' }
    Invoke-LabDocker -Arguments @('compose', 'config', '--quiet')
    if ($Device -eq 'gpu') {
        & nvidia-smi --query-gpu=name,driver_version --format=csv
        if ($LASTEXITCODE -ne 0) { throw 'Host NVIDIA check failed.' }
    }
    Write-Host "PASS: preflight ($Device). Container execution not yet verified."
    if (-not $CheckOnly) {
        New-Item -ItemType Directory -Force -Path 'runs', 'traces' | Out-Null
        Invoke-LabDocker -Arguments @('compose', 'build', $Device)
        Invoke-LabDocker -Arguments @('compose', 'run', '--rm', '-T', $Device, 'verify')
    }
}
finally {
    Pop-Location
}
