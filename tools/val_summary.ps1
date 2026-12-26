# nnU-Net internal validation (30 train-patient cases, official pipeline with TTA) per model,
# split into cases with and without an expert lesion so it is comparable with the T1 test numbers.
param([string]$Job = 'p3t03-liver-seg-1221-1338')
$aws = 'aws'
$b = "s3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg/$Job"
$tmp = Join-Path $env:TEMP 'p3_val.json'
foreach ($t in 'T2', 'T3', 'T4') {
    $k = & $aws s3 ls "$b/nnUNet_results_$t/" --recursive --region ap-northeast-2 | ForEach-Object { ("$_" -split '\s+')[-1] } | Where-Object { $_ -match 'validation/summary\.json$' } | Select-Object -First 1
    if (-not $k) { "$t : no validation summary"; continue }
    & $aws s3 cp "s3://<S3_BUCKET>/$k" $tmp --region ap-northeast-2 --only-show-errors
    $j = (Get-Content $tmp -Raw) -replace '\bNaN\b', 'null' | ConvertFrom-Json
    foreach ($cls in @($j.mean.PSObject.Properties.Name)) {
        $cases = @($j.metric_per_case | ForEach-Object { $_.metrics.$cls })
        $pos = @($cases | Where-Object { $_.n_ref -gt 0 })
        $neg = @($cases | Where-Object { $_.n_ref -eq 0 })
        $posD = ($pos | ForEach-Object { [double]$_.Dice } | Measure-Object -Average).Average
        $fpNeg = @($neg | Where-Object { $_.n_pred -gt 0 }).Count
        $tp = ($cases | Measure-Object -Property TP -Sum).Sum; $fp = ($cases | Measure-Object -Property FP -Sum).Sum; $fn = ($cases | Measure-Object -Property FN -Sum).Sum
        $glob = 2 * $tp / (2 * $tp + $fp + $fn)
        $pr = ($cases | Measure-Object -Property n_pred -Sum).Sum / [Math]::Max(1, ($cases | Measure-Object -Property n_ref -Sum).Sum)
        $name = if ($cls -eq '1') { 'liver lesion' } else { 'pancreatic lesion' }
        "{0} {1,-17}: nnU-Net mean {2:0.000} | cases with lesion n={3} Dice {4:0.000} | no-lesion cases n={5}, with false positive {6} | pooled Dice {7:0.000} | pred/GT voxels {8:0.00}" -f `
            $t, $name, [double]$j.mean.$cls.Dice, $pos.Count, $posD, $neg.Count, $fpNeg, $glob, $pr
    }
}
Remove-Item $tmp -ErrorAction SilentlyContinue
