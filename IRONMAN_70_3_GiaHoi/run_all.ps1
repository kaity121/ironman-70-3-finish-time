[CmdletBinding()]
param(
    [ValidateSet('Full','Check','Data','Development','FirstGate','Evaluation','V37','Publish','Reports','Demo')]
    [string]$Stage = 'Full',
    [ValidateRange(1,12)]
    [int]$Threads = 4,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $Python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Create .venv from requirements.txt or pass -Python with the path to python.exe.'
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$runner = Join-Path $PSScriptRoot 'tools/reproduce.py'
& $Python -X utf8 -B -u $runner --stage $Stage --threads $Threads
if ($LASTEXITCODE -ne 0) {
    throw "IRONMAN stage $Stage failed, exit $LASTEXITCODE. See work/logs and the stage log."
}
