# Prediction + comparison experiments job (stage 3c, stage 4).
# Usage: .\jobs\submit_model.ps1 -Stage3 <s3 prefix of expert stage3 output> [-Stage3Auto <prefix>] [-Instance ml.m5.4xlarge]
param(
    [Parameter(Mandatory)] [string]$Stage3,
    [string]$Stage3Auto = '',
    [string]$Reports = '',
    [string]$Instance = 'ml.m5.4xlarge',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-model-$(Get-Date -Format 'MMdd-HHmm')"
$s3 = $Stage3.TrimEnd('/')
$ch = @{
    stage3 = @{ uri = "$s3/"; mode = 'File' }
    futuremask = @{ uri = "$s3/futuremask/"; mode = 'File' }
}
if ($Stage3Auto) { $ch['stage3auto'] = @{ uri = $Stage3Auto; mode = 'File' } }
if ($Reports) { $ch['reports'] = @{ uri = $Reports; mode = 'File' } }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir (Join-Path $PSScriptRoot 'model') `
    -EntryPoint 'model_entry.py' -InstanceType $Instance -Cpu -VolumeGB 100 -MaxHours 4 -Channels $ch -Env @{ N_BOOT = '1000' } `
    -CheckpointS3 "$root/02_results/liver/model/$name/" -DryRun:$DryRun
