# Submit a SageMaker training job in script mode (PyTorch DLC), same pattern as the team's existing jobs.
# Code is packed from -SourceDir and uploaded to s3://.../00_admin/jobs/liver/<JobName>/source/.
# Example:
#   .\submit_job.ps1 -JobName p3t03-liver-overlap-1221-1400 -SourceDir ..\overlap -EntryPoint overlap_entry.py `
#       -InstanceType ml.m5.4xlarge -Cpu -VolumeGB 200 -MaxHours 6 `
#       -Channels @{ ct = @{ uri = '...'; mode = 'FastFile' }; split = @{ uri = '...'; mode = 'File' } } `
#       -CheckpointS3 's3://.../02_results/overlap/' -Env @{ NUM_PROC = '14' }
param(
    [Parameter(Mandatory)] [string]$JobName,
    [Parameter(Mandatory)] [string]$SourceDir,
    [Parameter(Mandatory)] [string]$EntryPoint,
    [Parameter(Mandatory)] [string]$InstanceType,
    [int]$VolumeGB = 200,
    [double]$MaxHours = 12,
    [switch]$Cpu,
    [hashtable]$Channels = @{},
    [hashtable]$Env = @{},
    [Parameter(Mandatory)] [string]$CheckpointS3,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$aws = 'aws'
$region = 'ap-northeast-2'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$role = '<SAGEMAKER_EXECUTION_ROLE_ARN>'
$image = if ($Cpu) { '763104351884.dkr.ecr.ap-northeast-2.amazonaws.com/pytorch-training:2.2-cpu-py310' }
         else { '763104351884.dkr.ecr.ap-northeast-2.amazonaws.com/pytorch-training:2.2-gpu-py310' }

$src = (Resolve-Path $SourceDir).Path
$tmp = Join-Path $env:TEMP "sm_$JobName"
New-Item -ItemType Directory -Force $tmp | Out-Null
$tgz = Join-Path $tmp 'sourcedir.tar.gz'
tar -czf $tgz -C $src .
if ($LASTEXITCODE -ne 0) { throw 'tar failed' }
$srcS3 = "$root/00_admin/jobs/liver/$JobName/source/sourcedir.tar.gz"

$inputs = @()
foreach ($k in $Channels.Keys) {
    $c = $Channels[$k]
    $inputs += @{
        ChannelName = $k
        InputMode = $(if ($c.mode) { $c.mode } else { 'File' })
        DataSource = @{ S3DataSource = @{ S3DataType = 'S3Prefix'; S3Uri = $c.uri; S3DataDistributionType = 'FullyReplicated' } }
    }
}
$spec = [ordered]@{
    TrainingJobName = $JobName
    RoleArn = $role
    AlgorithmSpecification = @{ TrainingImage = $image; TrainingInputMode = 'File' }
    HyperParameters = @{
        sagemaker_program = "`"$EntryPoint`""
        sagemaker_submit_directory = "`"$srcS3`""
        sagemaker_region = "`"$region`""
    }
    InputDataConfig = $inputs
    OutputDataConfig = @{ S3OutputPath = "$root/00_admin/jobs/liver/$JobName/output/" }
    ResourceConfig = @{ InstanceType = $InstanceType; InstanceCount = 1; VolumeSizeInGB = $VolumeGB }
    StoppingCondition = @{ MaxRuntimeInSeconds = [int]($MaxHours * 3600) }
    CheckpointConfig = @{ S3Uri = $CheckpointS3; LocalPath = '/opt/ml/checkpoints' }
    Environment = $Env
}
$json = $spec | ConvertTo-Json -Depth 10
$specFile = Join-Path $tmp 'spec.json'
[IO.File]::WriteAllText($specFile, $json, (New-Object Text.UTF8Encoding $false))
if ($DryRun) { $json; return }

& $aws s3 cp $tgz $srcS3 --region $region --only-show-errors
if ($LASTEXITCODE -ne 0) { throw 'source upload failed' }
& $aws sagemaker create-training-job --region $region --cli-input-json "file://$specFile" --output text
if ($LASTEXITCODE -ne 0) { throw "create-training-job failed for $JobName" }
"submitted $JobName"
