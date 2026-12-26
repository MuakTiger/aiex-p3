# Unattended follow-up job: experiment 5 with RepConTUR masks, then with the better of T2L/T3L.
param(
    [string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$InferJob = 'p3t03-liver-atlasinfer-1221-1344',
    [string]$PipeJob = 'p3t03-liver-pipeline-1221-1754', [string]$ReportsJob = 'p3t03-liver-reports-1221-1430',
    [string]$RepconturJob = 'p3t03-liver-repconturmasks-1221-1843', [string]$LongJob = 'p3t03-liver-seglong-1221-1824',
    [string]$Instance = 'ml.m5.24xlarge', [int]$Workers = 30,
    [string]$Exp5Sets = '', [string]$WaitHours = '14', [int]$MaxHours = 16, [switch]$DryRun
)
# each stage 3 worker holds two CTs and their ANTs images (~4-6 GB); 14 workers ran out of memory on ml.m5.4xlarge (64 GB)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-followup-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'pipeline\followup_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'stage3\*.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'model\model_entry.py') $stage
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
}
$envs = @{ SEG_JOB = $SegJob; INFER_JOB = $InferJob; PIPE_JOB = $PipeJob; REPORTS_JOB = $ReportsJob
           REPCONTUR_JOB = $RepconturJob; LONG_JOB = $LongJob; NUM_WORKERS = "$Workers"; ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = '2'; N_BOOT = '1000'
           SKIP_R1 = '1'; AUTO_PP = '1'; WAIT_H = $WaitHours }
if ($Exp5Sets) { $envs.EXP5_SETS = $Exp5Sets }   # e.g. 'R1=p3t03-liver-repconturmasks-1222-1030': only these sets
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'followup_entry.py' `
    -InstanceType $Instance -Cpu -VolumeGB 150 -MaxHours $MaxHours -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/followup/$name/" -DryRun:$DryRun
