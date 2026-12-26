# Orchestrator job: waits for upstream jobs, then stage 3 (expert) -> model -> stage 3 (auto) -> model.
# Usage: .\jobs\submit_pipeline.ps1 -SegJob <name> -InferJob <name> [-ReportsJob <name>] [-Instance ml.m5.24xlarge]
param(
    [Parameter(Mandatory)] [string]$SegJob,
    [Parameter(Mandatory)] [string]$InferJob,
    [string]$ReportsJob = '',
    [string]$Instance = 'ml.m5.24xlarge',
    [int]$Workers = 40,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-pipeline-$(Get-Date -Format 'MMdd-HHmm')"
# one flat source folder: orchestrator + stage 3 + model code
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'pipeline\pipeline_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'stage3\*.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'model\model_entry.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
}
$envs = @{ SEG_JOB = $SegJob; INFER_JOB = $InferJob; REPORTS_JOB = $ReportsJob; NUM_WORKERS = "$Workers";
           ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = '2'; N_BOOT = '1000' }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'pipeline_entry.py' `
    -InstanceType $Instance -Cpu -VolumeGB 300 -MaxHours 20 -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/pipeline/$name/" -DryRun:$DryRun
