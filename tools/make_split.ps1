# Builds the fixed patient-level split shared by every stage, and uploads it to S3.
# Outputs: patients.csv, scans.csv  ->  s3://.../02_results/split/
# Rules:
#   - test = 20% of patients, stratified by cohort (C22/C25) x (>= 2 distinct exam dates)
#   - representative scan per visit (patient, date): phase priority below
#   - seg_train: train patients, representative scans of first and last visit (max 2 per patient)
#   - test_eval: test patients, representative scans of every visit
param(
    [int]$Seed = 20261221,
    [double]$TestFraction = 0.2,
    [switch]$NoUpload
)
$ErrorActionPreference = 'Stop'
$aws = 'aws'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$out = Join-Path $PSScriptRoot '..\build\split'
New-Item -ItemType Directory -Force $out | Out-Null
$tmp = Join-Path $env:TEMP 'p3split'
New-Item -ItemType Directory -Force $tmp | Out-Null

& $aws s3 cp "$root/01_data/cancerverse/metadata/CancerVerse_dataset_metadata.csv" "$tmp\meta.csv" --region ap-northeast-2 --only-show-errors
& $aws s3 cp "$root/01_data/cancerverse/metadata/c22_ids.txt" "$tmp\c22.txt" --region ap-northeast-2 --only-show-errors
& $aws s3 cp "$root/01_data/cancerverse/metadata/c25_ids.txt" "$tmp\c25.txt" --region ap-northeast-2 --only-show-errors

$cohortOf = @{}
foreach ($c in 'c22', 'c25') { Get-Content "$tmp\$c.txt" | ForEach-Object { $t = $_.Trim(); if ($t) { $cohortOf[$t] = $c.ToUpper() } } }
$rows = Import-Csv "$tmp\meta.csv" -Encoding UTF8 | Where-Object { $cohortOf.ContainsKey($_.'CancerVerse ID') }
"scans: $(@($rows).Count)"

$phaseRank = @{ 'portal_venous' = 0; 'venous' = 1; 'arterial_late' = 2; 'arterial' = 3; 'arterial_early' = 4; 'non-contrast' = 5 }
$culture = [Globalization.CultureInfo]::InvariantCulture
$scans = foreach ($r in $rows) {
    $d = [datetime]::MinValue
    $fmts = [string[]]@('MM-dd-yyyy', 'M-d-yyyy', 'MM/dd/yyyy', 'M/d/yyyy', 'yyyy-MM-dd', 'MM-dd-yyyy HH:mm:ss')
    $ds = ''
    if ($r.exam_date -and $r.exam_date.Trim()) {
        if (-not [datetime]::TryParseExact($r.exam_date.Trim(), $fmts, $culture, [Globalization.DateTimeStyles]::None, [ref]$d)) {
            throw "unparsed exam_date '$($r.exam_date)' for $($r.'CancerVerse ID')"
        }
        $ds = $d.ToString('yyyy-MM-dd')
    }
    $pr = if ($phaseRank.ContainsKey($r.phase)) { $phaseRank[$r.phase] } else { 9 }
    [pscustomobject]@{
        cv_id = $r.'CancerVerse ID'; patient_id = $r.'Patient ID'; cohort = $cohortOf[$r.'CancerVerse ID']
        exam_date = $ds; phase = $r.phase; phase_rank = $pr
        sex = $r.sex; age = $r.age
    }
}

# patient table
$byPatient = $scans | Group-Object patient_id
$patients = foreach ($g in $byPatient) {
    $dates = $g.Group.exam_date | Where-Object { $_ } | Sort-Object -Unique
    [pscustomobject]@{
        patient_id = $g.Name; cohort = $g.Group[0].cohort; n_scans = $g.Count; n_dates = @($dates).Count
        stratum = "$($g.Group[0].cohort)_$(if (@($dates).Count -ge 2) { 'multi' } else { 'single' })"; split = 'train'
    }
}

# stratified, seeded selection of test patients
$rng = New-Object System.Random($Seed)
foreach ($s in ($patients | Group-Object stratum | Sort-Object Name)) {
    $list = @($s.Group | Sort-Object patient_id)
    for ($i = $list.Count - 1; $i -gt 0; $i--) { $j = $rng.Next($i + 1); $t = $list[$i]; $list[$i] = $list[$j]; $list[$j] = $t }
    $k = [int][Math]::Round($list.Count * $TestFraction)
    for ($i = 0; $i -lt $k; $i++) { $list[$i].split = 'test' }
    "stratum $($s.Name): patients $($list.Count), test $k"
}
$splitOf = @{}; $patients | ForEach-Object { $splitOf[$_.patient_id] = $_.split }

# visits and representative scans
$scanOut = New-Object System.Collections.Generic.List[object]
foreach ($g in $byPatient) {
    # scans without an exam date cannot be placed in time: kept as scans, excluded from visits
    foreach ($sc in ($g.Group | Where-Object { -not $_.exam_date })) {
        $scanOut.Add([pscustomobject]@{
            cv_id = $sc.cv_id; patient_id = $sc.patient_id; cohort = $sc.cohort; split = $splitOf[$sc.patient_id]
            exam_date = ''; visit_idx = -1; n_visits = 0; phase = $sc.phase
            is_rep = 0; seg_train = 0; test_eval = 0; sex = $sc.sex; age = $sc.age
        })
    }
    $visits = $g.Group | Where-Object { $_.exam_date } | Group-Object exam_date | Sort-Object Name
    $vi = 0
    $nv = @($visits).Count
    foreach ($v in $visits) {
        $ordered = @($v.Group | Sort-Object phase_rank, cv_id)
        for ($k = 0; $k -lt $ordered.Count; $k++) {
            $sc = $ordered[$k]
            $isRep = ($k -eq 0)
            $sp = $splitOf[$sc.patient_id]
            $segTrain = ($sp -eq 'train') -and $isRep -and (($vi -eq 0) -or ($vi -eq $nv - 1))
            $testEval = ($sp -eq 'test') -and $isRep
            $scanOut.Add([pscustomobject]@{
                cv_id = $sc.cv_id; patient_id = $sc.patient_id; cohort = $sc.cohort; split = $sp
                exam_date = $sc.exam_date; visit_idx = $vi; n_visits = $nv; phase = $sc.phase
                is_rep = [int]$isRep; seg_train = [int]$segTrain; test_eval = [int]$testEval
                sex = $sc.sex; age = $sc.age
            })
        }
        $vi++
    }
}

$patients | Select-Object patient_id, cohort, n_scans, n_dates, stratum, split | Sort-Object patient_id |
    Export-Csv "$out\patients.csv" -NoTypeInformation -Encoding UTF8
$scanOut | Sort-Object cv_id | Export-Csv "$out\scans.csv" -NoTypeInformation -Encoding UTF8

"--- summary"
"patients train/test: $(($patients | Where-Object split -eq 'train').Count) / $(($patients | Where-Object split -eq 'test').Count)"
"scans train/test: $(($scanOut | Where-Object split -eq 'train').Count) / $(($scanOut | Where-Object split -eq 'test').Count)"
"representative scans: $(($scanOut | Where-Object is_rep -eq 1).Count)"
"seg_train scans: $(($scanOut | Where-Object seg_train -eq 1).Count)  (C22 $(($scanOut | Where-Object { $_.seg_train -eq 1 -and $_.cohort -eq 'C22' }).Count), C25 $(($scanOut | Where-Object { $_.seg_train -eq 1 -and $_.cohort -eq 'C25' }).Count))"
"test_eval scans: $(($scanOut | Where-Object test_eval -eq 1).Count)"
"undated scans: $(($scanOut | Where-Object visit_idx -eq -1).Count)"
"patients with >= 2 dated visits: $(($patients | Where-Object n_dates -ge 2).Count)"

if (-not $NoUpload) {
    & $aws s3 cp "$out\patients.csv" "$root/02_results/split/patients.csv" --region ap-northeast-2 --only-show-errors
    & $aws s3 cp "$out\scans.csv" "$root/02_results/split/scans.csv" --region ap-northeast-2 --only-show-errors
    "uploaded to $root/02_results/split/"
}
Remove-Item -Recurse -Force $tmp
