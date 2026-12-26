# RepConTUR zero-shot job on test_eval scans.
#   default: R1 = CT only (RES) and R2 = CT + report (GSEG), metrics only
#   -SaveMasks -Modes RES: CT-only masks saved on the original CT grid (pred/R1/, 1 = liver tumor, 2 = pancreatic tumor)
# Usage: .\jobs\submit_repcontur.ps1 [-Smoke] [-Instance ml.g5.12xlarge] [-Modes RES] [-SaveMasks]
param([switch]$Smoke, [string]$Instance = 'ml.g5.12xlarge', [string]$Modes = 'RES,GSEG', [switch]$SaveMasks, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-repcontur$(if ($SaveMasks) { 'masks' })$(if ($Smoke) { '-smoke' })-$(Get-Date -Format 'MMdd-HHmm')"
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
}
$envs = @{ SMOKE = $(if ($Smoke) { '1' } else { '0' }); MODES = $Modes; SAVE_MASKS = $(if ($SaveMasks) { '1' } else { '0' }) }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir (Join-Path $PSScriptRoot 'repcontur') `
    -EntryPoint 'repcontur_entry.py' -InstanceType $Instance -VolumeGB 300 -MaxHours 8 -Channels $ch `
    -Env $envs -CheckpointS3 "$root/02_results/seg/$name/" -DryRun:$DryRun
