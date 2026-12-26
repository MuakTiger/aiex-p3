# Learning-based future-mask job (export + 3D U-Net V1/V2/V3 + evaluation), runs unattended.
# Usage: .\jobs\submit_futuremask.ps1 [-Instance ml.g6e.4xlarge] [-Smoke]
param([string]$Instance = 'ml.g6e.4xlarge', [switch]$Smoke, [int]$Epochs = 60, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-futuremask$(if ($Smoke) { '-smoke' })-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'futuremask\fm_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'stage3\*.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    organs_a = @{ uri = "$root/02_results/seg/p3t03-liver-seg-1221-1338/pred/T1/"; mode = 'FastFile' }
    organs_b = @{ uri = "$root/02_results/seg/p3t03-liver-atlasinfer-1221-1344/pred/T1/"; mode = 'FastFile' }
}
$envs = @{ SMOKE = $(if ($Smoke) { '1' } else { '0' }); FM_EPOCHS = "$Epochs"; MASK_SOURCE = 'expert'; ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = '2' }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'fm_entry.py' `
    -InstanceType $Instance -VolumeGB 200 -MaxHours 10 -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/futuremask/$name/" -DryRun:$DryRun
