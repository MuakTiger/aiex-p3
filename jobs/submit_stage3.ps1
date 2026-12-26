# Stage 3 job (registration, matching, RECIST, visit-pair table).
# Usage: .\jobs\submit_stage3.ps1 -OrgansA <s3 prefix> -OrgansB <s3 prefix> [-MaskSource expert] [-AutoSeg <s3 prefix>]
#        [-Patients all|test] [-Limit 6] [-Instance ml.m5.24xlarge] [-Workers 40]
param(
    [Parameter(Mandatory)] [string]$OrgansA,
    [string]$OrgansB = '',
    [string]$MaskSource = 'expert',
    [string]$AutoSeg = '',
    [string]$Patients = 'all',
    [int]$Limit = 0,
    [string]$Instance = 'ml.m5.24xlarge',
    [int]$Workers = 40,
    [string]$PatientIds = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$stamp = Get-Date -Format 'MMdd-HHmm'
$name = "p3t03-liver-stage3-$($MaskSource.ToLower())$(if ($Limit) { '-smoke' })-$stamp"
$ch = @{
    ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
    organs_a = @{ uri = $OrgansA; mode = 'FastFile' }
}
if ($OrgansB) { $ch['organs_b'] = @{ uri = $OrgansB; mode = 'FastFile' } }
if ($AutoSeg) { $ch['autoseg'] = @{ uri = $AutoSeg; mode = 'FastFile' } }
$envs = @{ MASK_SOURCE = $MaskSource; PATIENTS = $Patients; NUM_WORKERS = "$Workers"; ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = '2' }
if ($Limit) { $envs['LIMIT_PATIENTS'] = "$Limit" }
if ($PatientIds) { $envs['PATIENT_IDS'] = $PatientIds }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir (Join-Path $PSScriptRoot 'stage3') `
    -EntryPoint 'stage3_entry.py' -InstanceType $Instance -Cpu -VolumeGB 200 -MaxHours 10 -Channels $ch -Env $envs `
    -CheckpointS3 "$root/02_results/liver/stage3/$name/" -DryRun:$DryRun
