# Unattended extras: A = label-quality analysis (now), B = segmentation ensemble (after RepConTUR masks + T2L/T3L).
param(
    [string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$PipeJob = 'p3t03-liver-pipeline-1221-1754',
    [string]$ReportsJob = 'p3t03-liver-reports-1221-1430', [string]$RepconturJob = 'p3t03-liver-repconturmasks-1221-1843',
    [string]$LongJob = 'p3t03-liver-seglong-1221-1824',
    # evaluation-only mode: -NoLabelQuality -EnsWait 'jobA,jobB' -EnsLiver 'T2=job,...' -EnsPancreas 'T4=job,...' -EnsOut name
    [switch]$NoLabelQuality, [string]$EnsWait = '', [string]$EnsLiver = '', [string]$EnsPancreas = '', [string]$EnsOut = 'ensemble',
    [string]$WaitHours = '14', [int]$MaxHours = 16, [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-extras-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'pipeline\extras_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'model\model_entry.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
}
$envs = @{ SEG_JOB = $SegJob; PIPE_JOB = $PipeJob; REPORTS_JOB = $ReportsJob; REPCONTUR_JOB = $RepconturJob; LONG_JOB = $LongJob; N_BOOT = '1000'
           RUN_LABEL_QUALITY = $(if ($NoLabelQuality) { '0' } else { '1' }); ENS_OUT = $EnsOut; WAIT_H = $WaitHours }
if ($EnsWait) { $envs.ENS_WAIT = $EnsWait }; if ($EnsLiver) { $envs.ENS_LIVER = $EnsLiver }; if ($EnsPancreas) { $envs.ENS_PANCREAS = $EnsPancreas }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'extras_entry.py' `
    -InstanceType 'ml.m5.4xlarge' -Cpu -VolumeGB 100 -MaxHours $MaxHours -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/extras/$name/" -DryRun:$DryRun
