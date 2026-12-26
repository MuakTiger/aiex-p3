# Status of the current jobs (one describe call each).
$aws = 'aws'
$jobs = 'p3t03-liver-repconturmasks-1222-1020', 'p3t03-liver-seglong-t4l-1222-1020', 'p3t03-liver-extras-1222-1021',
        'p3t03-liver-extras-1222-1022', 'p3t03-liver-followup-1222-1022',
        'p3t03-liver-stats-1222-1049', 'p3t03-liver-stats-final-1222-1059', 'p3t03-liver-demo-1222-1054', 'p3t03-liver-fpcheck-1222-1807'
"now: $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
foreach ($j in $jobs) {
    $o = & $aws sagemaker describe-training-job --region ap-northeast-2 --training-job-name $j --query '[TrainingJobStatus,SecondaryStatus,FailureReason]' --output text 2>&1
    "$j`t$("$o".Substring(0, [Math]::Min(220, "$o".Length)))"
}
