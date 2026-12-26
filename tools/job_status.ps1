# Show status of this track's SageMaker jobs, and optionally the last log lines of one job.
# Usage: .\tools\job_status.ps1            -> list p3t03-liver-* jobs
#        .\tools\job_status.ps1 -Job NAME -Lines 40 [-Filter 'epoch|Error']
param([string]$Job = '', [int]$Lines = 30, [string]$Filter = '')
$aws = 'aws'
$r = 'ap-northeast-2'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
if (-not $Job) {
    $o = & $aws sagemaker list-training-jobs --region $r --name-contains p3t03-liver --sort-by CreationTime --sort-order Descending --max-results 20 --query 'TrainingJobSummaries[].[TrainingJobName,TrainingJobStatus,CreationTime]' --output text 2>&1
    foreach ($line in $o) {
        $n = ("$line" -split "`t")[0]
        $d = & $aws sagemaker describe-training-job --region $r --training-job-name $n --query '[SecondaryStatus,FailureReason,ResourceConfig.InstanceType]' --output text 2>&1
        "$line`t$d"
    }
    return
}
$s = & $aws logs describe-log-streams --region $r --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix $Job --query 'logStreams[0].logStreamName' --output text 2>&1
if (-not $s -or "$s" -eq 'None') { "no log stream yet"; return }
$ev = & $aws logs get-log-events --region $r --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$s" --limit 400 --query 'events[].message' --output text 2>&1
$msgs = ("$ev" -replace '[\u2580-\u259F]', '#') -split "`t"
if ($Filter) { $msgs = $msgs | Where-Object { $_ -match $Filter } }
$msgs | Select-Object -Last $Lines | ForEach-Object { $_.Substring(0, [Math]::Min(240, $_.Length)) }
