# Check which faster GPU training instances this account can start. Each probe job is stopped right after
# creation; an error at creation (quota 0, unknown type in this region) means the type is not usable.
param([string[]]$Types = @('ml.p5.48xlarge', 'ml.p5e.48xlarge', 'ml.p5en.48xlarge', 'ml.p5.4xlarge', 'ml.p4d.24xlarge',
                          'ml.p4de.24xlarge', 'ml.p6-b200.48xlarge', 'ml.g6e.48xlarge', 'ml.g6e.24xlarge'))
$ErrorActionPreference = 'Continue'
$aws = 'aws'
$region = 'ap-northeast-2'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$role = '<SAGEMAKER_EXECUTION_ROLE_ARN>'
$tmp = Join-Path $env:TEMP 'p3probe'
New-Item -ItemType Directory -Force $tmp | Out-Null
tar -czf "$tmp\sourcedir.tar.gz" -C (Join-Path $PSScriptRoot '..\jobs\probe') .
$src = "$root/00_admin/jobs/liver/probe/sourcedir.tar.gz"
& $aws s3 cp "$tmp\sourcedir.tar.gz" $src --region $region --only-show-errors
foreach ($t in $Types) {
    $name = "p3t03-liver-probe-$($t.Replace('ml.','').Replace('.','-'))-$(Get-Date -Format 'HHmmss')"
    $spec = @{
        TrainingJobName = $name; RoleArn = $role
        AlgorithmSpecification = @{ TrainingImage = '763104351884.dkr.ecr.ap-northeast-2.amazonaws.com/pytorch-training:2.2-gpu-py310'; TrainingInputMode = 'File' }
        HyperParameters = @{ sagemaker_program = '"probe.py"'; sagemaker_submit_directory = "`"$src`""; sagemaker_region = "`"$region`"" }
        InputDataConfig = @(@{ ChannelName = 'split'; DataSource = @{ S3DataSource = @{ S3DataType = 'S3Prefix'; S3Uri = "$root/02_results/split/"; S3DataDistributionType = 'FullyReplicated' } } })
        OutputDataConfig = @{ S3OutputPath = "$root/00_admin/jobs/liver/probe/output/" }
        ResourceConfig = @{ InstanceType = $t; InstanceCount = 1; VolumeSizeInGB = 50 }
        StoppingCondition = @{ MaxRuntimeInSeconds = 600 }
    } | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText("$tmp\spec.json", $spec, (New-Object Text.UTF8Encoding $false))
    $o = (& $aws sagemaker create-training-job --region $region --cli-input-json "file://$tmp\spec.json" --output text 2>&1 | ForEach-Object { "$_" }) -join ' '
    if ($LASTEXITCODE -eq 0) {
        & $aws sagemaker stop-training-job --region $region --training-job-name $name 2>&1 | Out-Null
        "{0,-22} OK (created, stopped immediately)" -f $t
    } else {
        $m = [regex]::Match($o, "\((\w+)\)[^:]*:\s*(.{0,170})")
        "{0,-22} NOT AVAILABLE: {1} {2}" -f $t, $m.Groups[1].Value, $m.Groups[2].Value
    }
}
Remove-Item -Recurse -Force $tmp
