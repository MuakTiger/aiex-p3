# One describe call per named job (fast). Usage: .\tools\status_jobs.ps1 -Jobs a,b,c
param([string]$Jobs)
$aws = 'aws'
foreach ($j in ($Jobs -split ',')) {
    $o = & $aws sagemaker describe-training-job --region ap-northeast-2 --training-job-name $j --query '[TrainingJobStatus,SecondaryStatus,TrainingEndTime]' --output text 2>&1
    "{0,-42} {1}" -f $j, (("$o") -replace '\s+', ' ')
}
