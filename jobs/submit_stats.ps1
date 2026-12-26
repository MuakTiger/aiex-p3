# Paired statistical comparisons + presentation figures (CPU). See jobs/stats/stats_entry.py.
#   -Final: wait for the 12-22 reruns (R1 fixed ensembles, T4L, experiment 5 with R1) and use them
# Usage: .\jobs\submit_stats.ps1 [-Final] [-Instance ml.m5.4xlarge] [-DryRun]
param([switch]$Final, [string]$Instance = 'ml.m5.4xlarge', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-stats$(if ($Final) { '-final' })-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'stats\stats_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'model\model_entry.py') $stage
$exp5 = 'T2=liver/pipeline/p3t03-liver-pipeline-1221-1754/T2,T3L=liver/followup/p3t03-liver-followup-1222-0821/T3L'
$ens = 'p3t03-liver-extras-1221-2039:ensemble'
$envs = @{ POSTPROC_JOB = 'p3t03-liver-postproc-1221-1655'; ENS_DROP_R1 = 'p3t03-liver-extras-1221-2039'
           PIPE_JOB = 'p3t03-liver-pipeline-1221-1754'; REPORTS_JOB = 'p3t03-liver-reports-1221-1430'; N_BOOT = '2000' }
if ($Final) {
    $ens += ',p3t03-liver-extras-1222-1021:ensemble,p3t03-liver-extras-1222-1022:ensemble_t4l'
    $exp5 += ',R1=liver/followup/p3t03-liver-followup-1222-1022/R1'
    $envs.WAIT = 'p3t03-liver-extras-1222-1021,p3t03-liver-followup-1222-1022,p3t03-liver-extras-1222-1022'
    $envs.WAIT_H = '20'
}
$envs.ENS_JOBS = $ens; $envs.EXP5_AUTO = $exp5
$ch = @{ split = @{ uri = "$root/02_results/split/"; mode = 'File' } }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'stats_entry.py' `
    -InstanceType $Instance -Cpu -VolumeGB 30 -MaxHours $(if ($Final) { 24 } else { 3 }) -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/stats/$name/" -DryRun:$DryRun
