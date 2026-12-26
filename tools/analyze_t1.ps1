# Why is T1 (AtlasNet-Tumors, no fine-tuning) low? Stratify test Dice by treatment, phase, slice thickness,
# lesion size and cohort, and split Dice into recall (missed tumor) and precision (extra tumor).
# Reads NIfTI headers of the test CTs with S3 range requests (first 64 KB only).
param([string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$RepJob = 'p3t03-liver-repcontur-1221-1420')
$ErrorActionPreference = 'Continue'
$aws = 'aws'
$bucket = '<S3_BUCKET>'
$root = 'students/P3_PROJECT/aws-p3-team03'
$tmp = Join-Path $env:TEMP 'p3_t1'
New-Item -ItemType Directory -Force $tmp | Out-Null
$out = Join-Path $PSScriptRoot '..\build\analysis'
New-Item -ItemType Directory -Force $out | Out-Null

# --- metrics
function Load($key) {
    $f = Join-Path $tmp ([IO.Path]::GetFileName($key))
    & $aws s3 cp "s3://$bucket/$key" $f --region ap-northeast-2 --only-show-errors 2>$null
    if (Test-Path $f) { Get-Content $f | Where-Object { $_.Trim() } | ForEach-Object { $_ -replace '\bNaN\b', 'null' | ConvertFrom-Json } }
}
$m = @{}
foreach ($t in 'T1', 'T2', 'T3') { $m[$t] = @{}; foreach ($g in 0..3) { Load "$root/02_results/seg/$SegJob/pred/metrics_${t}_gpu$g.jsonl" | ForEach-Object { $m[$t][$_.cv_id] = $_ } } }
$rep = @{}
Load "$root/02_results/seg/$RepJob/metrics_R_gpu0.jsonl" | Where-Object { $_.mode -eq 'RES' -and $_.target -eq 'liver tumor' } | ForEach-Object { $rep[$_.cv_id] = $_ }

# --- metadata: phase, treatment words in the same scan's report
$meta = Join-Path $tmp 'meta.csv'
& $aws s3 cp "s3://$bucket/$root/01_data/cancerverse/metadata/CancerVerse_dataset_metadata.csv" $meta --region ap-northeast-2 --only-show-errors
$tx = '(?i)\b(TACE|chemoemboli\w*|transarterial|radioemboli\w*|SIRT|Y-?90|ablat\w*|RFA|MWA|microwave|resect\w*|hepatectom\w*|lipiodol|sorafenib|lenvatinib|atezolizumab|SBRT|radiotherap\w*|chemotherap\w*)\b'
$scans = Import-Csv (Join-Path $PSScriptRoot '..\build\split\scans.csv') | Where-Object { $_.test_eval -eq '1' }
$want = @{}; $scans | ForEach-Object { $want[$_.cv_id] = $_ }
$info = @{}
Import-Csv $meta -Encoding UTF8 | Where-Object { $want.ContainsKey($_.'CancerVerse ID') } | ForEach-Object {
    $info[$_.'CancerVerse ID'] = @{ phase = $_.phase; tx = [bool]($_.report -match $tx); lipiodol = [bool]($_.report -match '(?i)lipiodol') }
}

# --- NIfTI headers via range request
$hdr = @{}
$hdrCache = Join-Path $out 'test_ct_headers.csv'
if (Test-Path $hdrCache) { Import-Csv $hdrCache | ForEach-Object { $hdr[$_.cv_id] = $_ } }
foreach ($s in $scans) {
    if ($hdr.ContainsKey($s.cv_id)) { continue }
    $f = Join-Path $tmp 'h.gz'
    & $aws s3api get-object --bucket $bucket --key "$root/01_data/cancerverse/ct/$($s.cv_id)/ct.nii.gz" --range 'bytes=0-65535' $f --region ap-northeast-2 2>$null | Out-Null
    try {
        $fs = [IO.File]::OpenRead($f)
        $gz = New-Object IO.Compression.GZipStream($fs, [IO.Compression.CompressionMode]::Decompress)
        $b = New-Object byte[] 352
        $n = 0; while ($n -lt 352) { $r = $gz.Read($b, $n, 352 - $n); if ($r -le 0) { break }; $n += $r }
        $gz.Close(); $fs.Close()
        $dims = 0..3 | ForEach-Object { [BitConverter]::ToInt16($b, 40 + 2 * $_) }
        $pix = 1..3 | ForEach-Object { [BitConverter]::ToSingle($b, 76 + 4 * $_) }
        $hdr[$s.cv_id] = [pscustomobject]@{ cv_id = $s.cv_id; nx = $dims[1]; ny = $dims[2]; nz = $dims[3]
            sx = [math]::Round($pix[0], 3); sy = [math]::Round($pix[1], 3); sz = [math]::Round($pix[2], 3)
            datatype = [BitConverter]::ToInt16($b, 70); scl_slope = [BitConverter]::ToSingle($b, 112); scl_inter = [BitConverter]::ToSingle($b, 116) }
    } catch { $hdr[$s.cv_id] = [pscustomobject]@{ cv_id = $s.cv_id; nx = ''; ny = ''; nz = ''; sx = ''; sy = ''; sz = ''; datatype = ''; scl_slope = ''; scl_inter = '' } }
}
$hdr.Values | Sort-Object cv_id | Export-Csv $hdrCache -NoTypeInformation

# --- table
$rows = foreach ($s in $scans) {
    $c = $s.cv_id; $t1 = $m['T1'][$c]
    if (-not $t1 -or -not ($t1.liver_lesion_gt_ml -gt 0)) { continue }
    $o = [ordered]@{ cv_id = $c; cohort = $s.cohort; phase = $info[$c].phase; tx = $info[$c].tx; lipiodol = $info[$c].lipiodol
        sz = [double]$hdr[$c].sz; gt_ml = [double]$t1.liver_lesion_gt_ml }
    foreach ($k in 'T1', 'T2', 'T3') {
        $x = $m[$k][$c]
        if ($x -and $null -ne $x.liver_lesion_dice) {
            $d = [double]$x.liver_lesion_dice; $p = [double]$x.liver_lesion_pred_ml; $g = [double]$x.liver_lesion_gt_ml
            $tp = $d * ($p + $g) / 2
            $o["${k}_dice"] = $d; $o["${k}_recall"] = if ($g -gt 0) { $tp / $g } else { $null }; $o["${k}_prec"] = if ($p -gt 0) { $tp / $p } else { $null }
            $o["${k}_vol_ratio"] = if ($g -gt 0) { $p / $g } else { $null }
        }
    }
    $r = $rep[$c]; if ($r -and $null -ne $r.dice) { $o['R1_dice'] = [double]$r.dice }
    [pscustomobject]$o
}
$rows | Export-Csv (Join-Path $out 't1_breakdown.csv') -NoTypeInformation

function Stat($v) {
    $v = @($v | Where-Object { $null -ne $_ -and "$_" -ne '' } | ForEach-Object { [double]$_ } | Sort-Object)
    if (-not $v.Count) { return '      -       ' }
    '{0,4} {1,5:N3} {2,5:N3}' -f $v.Count, ($v | Measure-Object -Average).Average, $v[[int]($v.Count / 2)]
}
function Line($name, $sub) {
    '{0,-34} T1 {1} | T2 {2} | RepConTUR {3}' -f $name, (Stat $sub.T1_dice), (Stat $sub.T2_dice), (Stat $sub.R1_dice)
}
"columns: n mean median (scan-level liver lesion Dice, scans with a GT lesion)"
Line 'all' $rows
"--- treatment words in the same report"
Line 'no treatment word' ($rows | Where-Object { -not $_.tx }); Line 'treatment word' ($rows | Where-Object { $_.tx }); Line 'lipiodol mentioned' ($rows | Where-Object { $_.lipiodol })
"--- contrast phase"
foreach ($ph in ($rows.phase | Sort-Object -Unique)) { Line "phase=$ph" ($rows | Where-Object { $_.phase -eq $ph }) }
"--- slice thickness (mm)"
Line 'sz <= 1.5' ($rows | Where-Object { $_.sz -gt 0 -and $_.sz -le 1.5 }); Line '1.5 < sz <= 3' ($rows | Where-Object { $_.sz -gt 1.5 -and $_.sz -le 3 }); Line 'sz > 3' ($rows | Where-Object { $_.sz -gt 3 })
"--- GT lesion volume"
Line 'GT < 5 mL' ($rows | Where-Object { $_.gt_ml -lt 5 }); Line '5 <= GT < 50 mL' ($rows | Where-Object { $_.gt_ml -ge 5 -and $_.gt_ml -lt 50 }); Line 'GT >= 50 mL' ($rows | Where-Object { $_.gt_ml -ge 50 })
"--- cohort"
Line 'C22' ($rows | Where-Object { $_.cohort -eq 'C22' }); Line 'C25 (liver metastases)' ($rows | Where-Object { $_.cohort -eq 'C25' })
"--- missed tumor vs extra tumor (median over scans)"
foreach ($k in 'T1', 'T2') { "{0}: recall {1}  precision {2}  pred/GT volume {3}" -f $k, (Stat $rows."${k}_recall"), (Stat $rows."${k}_prec"), (Stat $rows."${k}_vol_ratio") }
"--- CT header check"
"datatypes: " + (($hdr.Values | Group-Object datatype | ForEach-Object { "$($_.Name)x$($_.Count)" }) -join ', ')
"scl_slope/inter: " + (($hdr.Values | Group-Object { "$($_.scl_slope)/$($_.scl_inter)" } | Sort-Object Count -Descending | Select-Object -First 4 | ForEach-Object { "$($_.Name) x$($_.Count)" }) -join ', ')
"slice thickness: " + (($hdr.Values | Group-Object { if ([double]$_.sz -le 1.5) { '<=1.5' } elseif ([double]$_.sz -le 3) { '1.5-3' } else { '>3' } } | ForEach-Object { "$($_.Name) x$($_.Count)" }) -join ', ')
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
