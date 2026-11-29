[CmdletBinding()]
param(
    [ValidateSet('s00_check_inputs','s01_verify','s09_figs_demo','s13_final_check')]
    [string]$Until = 's13_final_check',
    [ValidateRange(1,12)]
    [int]$Threads = 2,
    [string]$Python,
    [string]$ProjectV1
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (!$Python) {
    $Python = Join-Path $root '.venv/Scripts/python.exe'
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$vars = @{
    KHUE_DIR = (Join-Path $root 'reference/khue')
    DAO_DIR = (Join-Path $root 'data/dao')
    OUT_DIR = (Join-Path $PSScriptRoot 'out')
    THREADS = [string]$Threads
    PROJ_DIR = $null
}
if ($ProjectV1) {
    $vars.PROJ_DIR = (Resolve-Path -LiteralPath $ProjectV1).Path
}
$old = @{}
foreach ($key in $vars.Keys) {
    $old[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
    [Environment]::SetEnvironmentVariable($key,$vars[$key],'Process')
}
try {
    $work = Join-Path $vars.OUT_DIR 'work'
    [IO.Directory]::CreateDirectory($work) | Out-Null
    $log = Join-Path $vars.OUT_DIR 'run_log.txt'
    $steps = @('s00_check_inputs','s01_verify','s02_rebuild','s03_mrq1','s04_groups_fig',
        's05a_location_map','s05_rq2_fit','s06_rq2_analysis','s07_quantile_fit','s08_intervals',
        's09_figs_demo','s10_dataqc','s11_audit_models','s12_v1_input_check','s13_final_check')
    foreach ($step in $steps) {
        $stamp = Join-Path $work ".done_$step"
        if (!(Test-Path -LiteralPath $stamp)) {
            $entry = Join-Path $PSScriptRoot "code/$step.py"
            "Start $step" | Tee-Object -FilePath $log -Append
            & $Python -X utf8 -B -u $entry 2>&1 | Tee-Object -FilePath $log -Append
            if ($LASTEXITCODE -ne 0) {
                throw "$step exited $LASTEXITCODE. Resume using the same command. See $log."
            }
            New-Item -ItemType File -Path $stamp | Out-Null
        } else {
            "Existing $step"
        }
        if ($step -eq $Until) {
            break
        }
    }
} finally {
    foreach ($key in $vars.Keys) {
        [Environment]::SetEnvironmentVariable($key,$old[$key],'Process')
    }
}
