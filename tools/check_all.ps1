# Local static checks and viewer smoke test (no AWS calls, no data leaves the machine).
#   1. Python syntax of every job script (py -m py_compile; needs the Windows "py" launcher)
#   2. PowerShell syntax of every .ps1 under jobs/ and tools/
#   3. JavaScript syntax of web/app.js (node --check, if node is installed)
#   4. Viewer server: starts tools/serve_web.ps1 on a spare port, checks pages, MIME types, security headers,
#      path traversal and method handling, then stops it
#   5. De-identification of the viewer bundle: data.json has no CV ids or dates, NIfTI header text fields empty
# Usage: powershell -ExecutionPolicy Bypass -File tools\check_all.ps1 [-Port 8765]
param([int]$Port = 8765)
$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$fail = 0; $pass = 0
function Ok($name) { $script:pass++; "PASS  $name" }
function Bad($name, $why) { $script:fail++; "FAIL  $name : $why" }

# 1. Python
$py = Get-Command py -ErrorAction SilentlyContinue
$pyFiles = Get-ChildItem (Join-Path $root 'jobs') -Recurse -Filter *.py
if ($py) {
    foreach ($f in $pyFiles) {
        $o = & py -c "import py_compile,sys; py_compile.compile(sys.argv[1], doraise=True)" $f.FullName 2>&1
        if ($LASTEXITCODE -eq 0) { Ok "python  $($f.FullName.Substring($root.Length + 1))" } else { Bad "python  $($f.Name)" ("$o" -split "`n")[-1] }
    }
} else { "SKIP  python syntax (py launcher not found)" }

# 2. PowerShell
foreach ($f in Get-ChildItem (Join-Path $root 'jobs'), (Join-Path $root 'tools') -Recurse -Filter *.ps1) {
    $tok = $null; $errs = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$tok, [ref]$errs)
    if ($errs.Count -eq 0) { Ok "pwsh    $($f.FullName.Substring($root.Length + 1))" } else { Bad "pwsh    $($f.Name)" $errs[0].Message }
}

# 3. JavaScript
if (Get-Command node -ErrorAction SilentlyContinue) {
    $o = & node --check (Join-Path $root 'web\app.js') 2>&1
    if ($LASTEXITCODE -eq 0) { Ok 'js      web\app.js' } else { Bad 'js      web\app.js' "$o" }
} else { "SKIP  javascript syntax (node not found)" }

# 4. Viewer server
$srv = Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'serve_web.ps1'), '-Port', $Port `
    -PassThru -WindowStyle Hidden
try {
    $base = "http://localhost:$Port"
    $up = $false
    foreach ($i in 1..20) { try { $null = Invoke-WebRequest "$base/" -UseBasicParsing -TimeoutSec 2; $up = $true; break } catch { Start-Sleep -Milliseconds 500 } }
    if (-not $up) { Bad 'server  start' "no answer on $base" } else {
        function Code($path, $method = 'GET') {
            try { (Invoke-WebRequest "$base$path" -Method $method -UseBasicParsing -TimeoutSec 10).StatusCode } catch { if ($_.Exception.Response) { [int]$_.Exception.Response.StatusCode } else { -1 } }
        }
        $r = Invoke-WebRequest "$base/" -UseBasicParsing
        if ($r.Headers['X-Content-Type-Options'] -eq 'nosniff' -and $r.Headers['Cache-Control'] -eq 'no-store' -and $r.Headers['X-Frame-Options'] -eq 'DENY') { Ok 'server  security headers' } else { Bad 'server  security headers' 'missing nosniff / no-store / DENY' }
        if ($r.Content -match "Content-Security-Policy" -and $r.Content -match "connect-src 'self'") { Ok 'server  CSP same-origin only' } else { Bad 'server  CSP' 'meta CSP missing' }
        if ($r.Content -notmatch 'https?://(?!localhost)') { Ok 'page    no external URLs' } else { Bad 'page    external URLs' 'index.html references a remote host' }
        $js = (Invoke-WebRequest "$base/app.js" -UseBasicParsing).Headers['Content-Type']
        if ($js -like 'text/javascript*') { Ok 'server  JS MIME type' } else { Bad 'server  JS MIME type' $js }
        foreach ($p in '/vendor/niivue.umd.js', '/style.css') { if ((Code $p) -eq 200) { Ok "server  GET $p" } else { Bad "server  GET $p" (Code $p) } }
        foreach ($p in '/../tools/serve_web.ps1', '/%2e%2e/tools/serve_web.ps1', '/..%5ctools%5cserve_web.ps1', '/C:/Windows/win.ini', '/nope.txt') {
            $c = Code $p; if ($c -in 400, 403, 404) { Ok "server  refuses $p ($c)" } else { Bad "server  refuses $p" "status $c" }
        }
        $c = Code '/' 'POST'; if ($c -eq 405) { Ok 'server  POST -> 405' } else { Bad 'server  POST' "status $c" }
        if (Test-Path (Join-Path $root 'web\data\data.json')) { if ((Code '/data/data.json') -eq 200) { Ok 'server  data.json' } else { Bad 'server  data.json' 'not served' } }
    }
} finally {
    if ($srv -and -not $srv.HasExited) { Stop-Process -Id $srv.Id -Force }
}

# 5. De-identification of the viewer bundle (only if it was downloaded)
$dj = Join-Path $root 'web\data\data.json'
if (Test-Path $dj) {
    $raw = Get-Content $dj -Raw
    if ($raw -notmatch 'CV_\d{8}' -and $raw -notmatch '\b(19|20)\d{2}-\d{2}-\d{2}\b') { Ok 'deid    data.json has no CancerVerse ids or dates' } else { Bad 'deid    data.json' 'contains an id or a date' }
    $bad = 0; $n = 0
    foreach ($f in Get-ChildItem (Split-Path $dj) -Filter *.nii.gz) {
        $n++
        $fs = [IO.File]::OpenRead($f.FullName); $gz = New-Object IO.Compression.GZipStream($fs, [IO.Compression.CompressionMode]::Decompress)
        $buf = New-Object byte[] 352; $k = 0; while ($k -lt 352) { $m = $gz.Read($buf, $k, 352 - $k); if ($m -le 0) { break }; $k += $m }; $gz.Close(); $fs.Close()
        $txt = ([Text.Encoding]::ASCII.GetString($buf, 4, 14) + [Text.Encoding]::ASCII.GetString($buf, 148, 104) + [Text.Encoding]::ASCII.GetString($buf, 328, 16)) -replace "`0", ''
        if ($txt.Trim() -and $txt.Trim() -ne 'n+1') { $bad++ }
    }
    if ($bad -eq 0) { Ok "deid    $n NIfTI headers have empty text fields" } else { Bad 'deid    NIfTI headers' "$bad files with text" }
} else { "SKIP  de-identification (web\data\data.json not downloaded)" }

""
"passed $pass, failed $fail"
if ($fail) { exit 1 }
