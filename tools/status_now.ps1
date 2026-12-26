# Status of named jobs (one describe call each) - used when the full job list is slow.
param([string[]]$Jobs = @('p3t03-liver-pipeline-1221-1642', 'p3t03-liver-repcontur-1221-1420', 'p3t03-liver-postproc-1221-1655'))
$aws = 'aws'
foreach ($j in $Jobs) {
    $o = & $aws sagemaker describe-training-job --region ap-northeast-2 --training-job-name $j --query '[TrainingJobStatus,SecondaryStatus,FailureReason]' --output text 2>&1
    "$j`t$o"
}
