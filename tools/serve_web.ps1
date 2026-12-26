# Local-only static file server for the 3D viewer in web/.
# Listens on http://localhost:<Port>/ (loopback only, no admin rights needed). GET/HEAD only,
# no directory listing, requests outside web/ are refused. Stop with Ctrl+C.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\serve_web.ps1 [-Port 8000] [-Open]
param([int]$Port = 8000, [switch]$Open)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\web')).TrimEnd('\')
if (-not (Test-Path (Join-Path $root 'data\data.json'))) {
    Write-Warning "web\data\data.json not found. Download the demo bundle first (see docs\results.md)."
}
$mime = @{
    '.html' = 'text/html; charset=utf-8'; '.js' = 'text/javascript; charset=utf-8'; '.css' = 'text/css; charset=utf-8'
    '.json' = 'application/json; charset=utf-8'; '.png' = 'image/png'; '.svg' = 'image/svg+xml'; '.ico' = 'image/x-icon'
    '.txt' = 'text/plain; charset=utf-8'; '.gz' = 'application/octet-stream'; '.nii' = 'application/octet-stream'
}
$prefix = "http://localhost:$Port/"
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($prefix)
try { $listener.Start() } catch { Write-Error "Cannot listen on $prefix ($($_.Exception.Message)). Try another port: -Port 8010"; exit 1 }
Write-Host "3D viewer: $prefix   (local only; Ctrl+C to stop)"
if ($Open) { Start-Process $prefix }

function Send($res, [int]$code, [byte[]]$body, [string]$type, [bool]$head) {
    $res.StatusCode = $code
    $res.ContentType = $type
    $res.Headers['X-Content-Type-Options'] = 'nosniff'
    $res.Headers['Referrer-Policy'] = 'no-referrer'
    $res.Headers['Cache-Control'] = 'no-store'
    $res.Headers['X-Frame-Options'] = 'DENY'
    $res.ContentLength64 = $body.Length
    if (-not $head -and $body.Length) { $res.OutputStream.Write($body, 0, $body.Length) }
}
$text = { param($s) [Text.Encoding]::UTF8.GetBytes($s) }

try {
    while ($listener.IsListening) {
        $task = $listener.GetContextAsync()
        while (-not $task.AsyncWaitHandle.WaitOne(500)) { }   # short waits keep Ctrl+C responsive
        $ctx = $task.GetAwaiter().GetResult()
        $req = $ctx.Request; $res = $ctx.Response
        $code = 200
        try {
            $head = $req.HttpMethod -eq 'HEAD'
            if (-not $req.IsLocal) { $code = 403; Send $res 403 (& $text 'forbidden') 'text/plain' $head; continue }
            if ($req.HttpMethod -ne 'GET' -and -not $head) { $code = 405; Send $res 405 (& $text 'method not allowed') 'text/plain' $head; continue }
            $rel = [Uri]::UnescapeDataString($req.Url.AbsolutePath).TrimStart('/')
            if ($rel -eq '') { $rel = 'index.html' }
            $full = $null
            if ($rel -notmatch '[:*?"<>|]') { $full = [IO.Path]::GetFullPath((Join-Path $root ($rel -replace '/', '\'))) }
            if (-not $full -or -not $full.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path -LiteralPath $full -PathType Leaf)) {
                $code = 404; Send $res 404 (& $text 'not found') 'text/plain' $head; continue
            }
            $ext = [IO.Path]::GetExtension($full).ToLowerInvariant()
            $type = if ($mime.ContainsKey($ext)) { $mime[$ext] } else { 'application/octet-stream' }
            Send $res 200 ([IO.File]::ReadAllBytes($full)) $type $head
        } catch {
            $code = 500
            try { Send $res 500 (& $text 'server error') 'text/plain' $false } catch { }
        } finally {
            try { $res.Close() } catch { }
            Write-Host ("{0} {1} {2} {3}" -f (Get-Date -Format 'HH:mm:ss'), $code, $req.HttpMethod, $req.Url.AbsolutePath)
        }
    }
} finally {
    $listener.Stop(); $listener.Close()
}
