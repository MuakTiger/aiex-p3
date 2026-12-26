# Build the de-identified data bundle for the local 3D viewer. Usage: .\jobs\submit_demo.ps1
param(
    [string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$PipeJob = 'p3t03-liver-pipeline-1221-1754',
    [string]$LongJob = 'p3t03-liver-seglong-1221-1824', [int]$NC22 = 4, [int]$NC25 = 2,
    # -T4LJob: also export T4L liver + pancreatic lesion masks (waits for that job up to -WaitHours)
    [string]$T4LJob = '', [string]$WaitHours = '14', [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-demo-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'demo\demo_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'model\model_entry.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
}
$envs = @{ SEG_JOB = $SegJob; PIPE_JOB = $PipeJob; LONG_JOB = $LongJob; N_C22 = "$NC22"; N_C25 = "$NC25" }
if ($T4LJob) { $envs.T4L_JOB = $T4LJob; $envs.WAIT_H = $WaitHours }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'demo_entry.py' `
    -InstanceType 'ml.m5.4xlarge' -Cpu -VolumeGB 60 -MaxHours $(if ($T4LJob) { [int][double]$WaitHours + 2 } else { 2 }) -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/demo/$name/" -DryRun:$DryRun
"bundle: $root/02_results/liver/demo/$name/demo_bundle/"
