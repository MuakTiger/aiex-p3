# False-positive cause analysis for T3L+pp on the test scans (CPU job). See jobs/fpcheck/fp_entry.py.
# Usage: .\jobs\submit_fpcheck.ps1 [-Model T3L] [-DryRun]
param([string]$Model = 'T3L', [string]$LongJob = 'p3t03-liver-seglong-1221-1824', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-fpcheck-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'fpcheck\fp_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'stage3\reports.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
}
$envs = @{ MODEL = $Model; LONG_JOB = $LongJob; SEG_JOB = 'p3t03-liver-seg-1221-1338'; REPORTS_JOB = 'p3t03-liver-reports-1221-1430' }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'fp_entry.py' `
    -InstanceType 'ml.m5.4xlarge' -Cpu -VolumeGB 60 -MaxHours 3 -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/fpcheck/$name/" -DryRun:$DryRun
