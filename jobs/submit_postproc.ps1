# False-positive post-processing analysis on test predictions. Usage: .\jobs\submit_postproc.ps1 [-SegJob ...]
param([string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$Models = 'T1,T2,T3,T4', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-postproc-$(Get-Date -Format 'MMdd-HHmm')"
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    pred = @{ uri = "$root/02_results/seg/$SegJob/pred/"; mode = 'FastFile' }
    organs = @{ uri = "$root/02_results/seg/$SegJob/pred/T1/"; mode = 'FastFile' }
}
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir (Join-Path $PSScriptRoot 'postproc') `
    -EntryPoint 'postproc_entry.py' -InstanceType 'ml.m5.4xlarge' -Cpu -VolumeGB 50 -MaxHours 2 -Channels $ch `
    -Env @{ MODELS = $Models; NUM_PROC = '14' } -CheckpointS3 "$root/02_results/seg/$name/" -DryRun:$DryRun
