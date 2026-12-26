# Last pseudo Dice / EMA lines of the T2-T4 nnU-Net training logs (synced to S3 by the seg job).
param([string]$Job = 'p3t03-liver-seg-1221-1338')
$aws = 'aws'
$b = "s3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg/$Job"
$tmp = Join-Path $env:TEMP 'p3_tl.txt'
foreach ($t in 'T2', 'T3', 'T4') {
    $keys = & $aws s3 ls "$b/nnUNet_results_$t/" --recursive --region ap-northeast-2 | ForEach-Object { ("$_" -split '\s+')[-1] } | Where-Object { $_ -match 'training_log_.*\.txt$' }
    if (-not $keys) { "$t : no training log yet"; continue }
    $k = @($keys)[-1]
    & $aws s3 cp "s3://<S3_BUCKET>/$k" $tmp --region ap-northeast-2 --only-show-errors
    $l = Get-Content $tmp
    $ep = ($l | Select-String 'Epoch (\d+)\s*$' | Select-Object -Last 1)
    $pd = ($l | Select-String 'Pseudo dice' | Select-Object -Last 1)
    $ema = ($l | Select-String 'Yayy|best EMA|ema pseudo|New best' | Select-Object -Last 1)
    $mv = ($l | Select-String 'Mean Validation Dice' | Select-Object -Last 1)
    $f = { param($m) if ($m) { $m.Line.Trim() } else { '-' } }
    "$t : $(& $f $ep) | $(& $f $pd) | $(& $f $ema) | $(& $f $mv)"
}
Remove-Item $tmp -ErrorAction SilentlyContinue
