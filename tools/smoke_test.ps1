#requires -Version 5.1
<#
.SYNOPSIS
Prueba de humo de los endpoints del firmware ESP32-S3 (YOLO26 + Moondream2).

.DESCRIPTION
Consulta el panel, la API del ESP32 y, opcionalmente, el servidor Moondream2.
Es de solo lectura sobre el ESP32: no modifica umbrales, WiFi ni configuracion.
El unico efecto es abrir brevemente el stream MJPEG (si no se pasa -SkipStream)
y pedir una captura JPEG (si no se pasa -SkipCapture).

.EXAMPLE
.\tools\smoke_test.ps1 -DeviceIp 192.168.1.42

.EXAMPLE
.\tools\smoke_test.ps1 -DeviceIp 192.168.1.42 -MoondreamUrl http://192.168.1.50:8000 -SampleImage .\rostro.jpg
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$DeviceIp,
    [int]$HttpPort = 80,
    [int]$StreamPort = 81,
    [string]$MoondreamUrl = "",
    [string]$SampleImage = "",
    [switch]$SkipStream,
    [switch]$SkipCapture,
    [int]$TimeoutSec = 10
)

$ErrorActionPreference = 'Stop'
$script:PassCount = 0
$script:FailCount = 0

function Write-Check {
    param([bool]$Ok, [string]$Name, [string]$Detail = "")
    $suffix = if ($Detail) { " - $Detail" } else { "" }
    if ($Ok) {
        $script:PassCount++
        Write-Host ("[PASS] {0}{1}" -f $Name, $suffix) -ForegroundColor Green
    } else {
        $script:FailCount++
        Write-Host ("[FAIL] {0}{1}" -f $Name, $suffix) -ForegroundColor Red
    }
}

function Write-Info {
    param([string]$Message)
    Write-Host ("[INFO] {0}" -f $Message) -ForegroundColor Cyan
}

function Invoke-HttpBytes {
    param(
        [string]$Url,
        [string]$Method = 'GET',
        [byte[]]$Body = $null,
        [string]$ContentType = '',
        [int]$Timeout = 10
    )
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = $Method
    $req.Timeout = $Timeout * 1000
    $req.ReadWriteTimeout = $Timeout * 1000
    if ($ContentType) { $req.ContentType = $ContentType }
    if ($null -ne $Body) {
        $req.ContentLength = $Body.Length
        $s = $req.GetRequestStream()
        try { $s.Write($Body, 0, $Body.Length) } finally { $s.Close() }
    }
    $resp = $req.GetResponse()
    try {
        $ms = New-Object System.IO.MemoryStream
        $resp.GetResponseStream().CopyTo($ms)
        return [pscustomobject]@{
            Status      = [int]$resp.StatusCode
            ContentType = $resp.ContentType
            Bytes       = $ms.ToArray()
        }
    } finally {
        $resp.Close()
    }
}

function Get-UrlBytes {
    param([string]$Url, [int]$Timeout = 10)
    $r = Invoke-HttpBytes -Url $Url -Timeout $Timeout
    return [pscustomobject]@{
        Status = $r.Status
        Type   = $r.ContentType
        Text   = [System.Text.Encoding]::UTF8.GetString($r.Bytes)
        Bytes  = $r.Bytes
    }
}

if ($DeviceIp -match '^https?://') { $DeviceIp = $DeviceIp -replace '^https?://', '' }
$DeviceIp = ($DeviceIp -split '/')[0]
$base = "http://{0}:{1}" -f $DeviceIp, $HttpPort
Write-Info ("Probando ESP32 en {0}" -f $base)

# --- Panel web y archivos estaticos ---
try {
    $r = Get-UrlBytes -Url ($base + '/') -Timeout $TimeoutSec
    Write-Check ($r.Status -eq 200 -and $r.Text -match 'overlay-canvas') 'GET / (panel)' `
        ("HTTP {0}, {1}, {2} B" -f $r.Status, $r.Type, $r.Bytes.Length)
} catch {
    Write-Check $false 'GET / (panel)' $_.Exception.Message
}

try {
    $r = Get-UrlBytes -Url ($base + '/config') -Timeout $TimeoutSec
    Write-Check ($r.Status -eq 200 -and $r.Text -match 'server-form') 'GET /config' `
        ("HTTP {0}, {1}, {2} B" -f $r.Status, $r.Type, $r.Bytes.Length)
} catch {
    Write-Check $false 'GET /config' $_.Exception.Message
}

# --- Metricas ---
try {
    $j = (Get-UrlBytes -Url ($base + '/api/metrics') -Timeout $TimeoutSec).Text | ConvertFrom-Json
    $ok = ($null -ne $j.free_heap_kb) -and ($null -ne $j.free_psram_kb) -and ($null -ne $j.uptime_s)
    Write-Check $ok 'GET /api/metrics' `
        ("RAM libre {0} KB, PSRAM libre {1} KB, modo {2}, IP {3}, uptime {4} s" -f `
            $j.free_heap_kb, $j.free_psram_kb, $j.wifi_mode, $j.ip_addr, $j.uptime_s)
} catch {
    Write-Check $false 'GET /api/metrics' $_.Exception.Message
}

# --- Umbrales actuales ---
try {
    $j = (Get-UrlBytes -Url ($base + '/api/threshold') -Timeout $TimeoutSec).Text | ConvertFrom-Json
    $ok = ($j.threshold -ge 0.01) -and ($j.threshold -le 1.0) -and `
          ($j.moondream_threshold -ge 0.01) -and ($j.moondream_threshold -le 1.0)
    Write-Check $ok 'GET /api/threshold' `
        ("threshold={0}, moondream_threshold={1}" -f $j.threshold, $j.moondream_threshold)
} catch {
    Write-Check $false 'GET /api/threshold' $_.Exception.Message
}

# --- Estado del servidor externo ---
try {
    $j = (Get-UrlBytes -Url ($base + '/api/server') -Timeout $TimeoutSec).Text | ConvertFrom-Json
    $ok = ($null -ne $j.PSObject.Properties['connected']) -and ($null -ne $j.PSObject.Properties['status'])
    Write-Check $ok 'GET /api/server' `
        ("status={0}, configured={1}, host={2}, port={3}, tls={4}, connected={5}" -f `
            $j.status, $j.configured, $j.host, $j.port, $j.use_tls, $j.connected)
} catch {
    Write-Check $false 'GET /api/server' $_.Exception.Message
}

# --- Detecciones YOLO ---
try {
    $j = (Get-UrlBytes -Url ($base + '/api/detections') -Timeout $TimeoutSec).Text | ConvertFrom-Json
    $count = 0
    if ($null -ne $j.detections) { $count = @($j.detections).Count }
    $ok = ($null -ne $j.PSObject.Properties['detections']) -and ($j.orig_width -gt 0) -and ($j.orig_height -gt 0)
    Write-Check $ok 'GET /api/detections' `
        ("{0} deteccion(es), resolucion original {1}x{2}" -f $count, $j.orig_width, $j.orig_height)
} catch {
    Write-Check $false 'GET /api/detections' $_.Exception.Message
}

# --- Ultima respuesta de Moondream2 ---
try {
    $j = (Get-UrlBytes -Url ($base + '/api/moondream') -Timeout $TimeoutSec).Text | ConvertFrom-Json
    $ok = ($null -ne $j.PSObject.Properties['valid'])
    if ($j.valid) {
        $ans = [string]$j.answer
        if ($ans.Length -gt 60) { $ans = $ans.Substring(0, 60) + '...' }
        $bboxOk = ($null -ne $j.x) -and ($null -ne $j.y) -and ($null -ne $j.w) -and ($null -ne $j.h)
        Write-Check ($ok -and $bboxOk -and ($ans.Trim().Length -gt 0)) 'GET /api/moondream' `
            ("valid=true, answer=""{0}"", score={1}, bbox=({2},{3},{4},{5}), age={6} ms" -f `
                $ans, $j.score, $j.x, $j.y, $j.w, $j.h, $j.age_ms)
    } else {
        Write-Check $ok 'GET /api/moondream' 'valid=false (todavia no hay respuesta del servidor)'
    }
} catch {
    Write-Check $false 'GET /api/moondream' $_.Exception.Message
}

# --- Captura JPEG ---
if (-not $SkipCapture) {
    try {
        $r = Invoke-HttpBytes -Url ($base + '/api/capture') -Timeout $TimeoutSec
        $isJpeg = ($r.Bytes.Length -ge 2) -and ($r.Bytes[0] -eq 0xFF) -and ($r.Bytes[1] -eq 0xD8)
        Write-Check ($r.Status -eq 200 -and $isJpeg) 'GET /api/capture' `
            ("HTTP {0}, {1}, {2} B, magic JPEG={3}" -f $r.Status, $r.ContentType, $r.Bytes.Length, $isJpeg)
    } catch {
        Write-Check $false 'GET /api/capture' $_.Exception.Message
    }
}

# --- Stream MJPEG (puerto 81): solo comprueba cabecera HTTP ---
if (-not $SkipStream) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        if (-not $client.ConnectAsync($DeviceIp, $StreamPort).Wait(3000)) {
            throw "timeout conectando a puerto $StreamPort"
        }
        $stream = $client.GetStream()
        $stream.ReadTimeout = 5000
        $buf = New-Object byte[] 256
        $n = $stream.Read($buf, 0, $buf.Length)
        $head = [System.Text.Encoding]::ASCII.GetString($buf, 0, [Math]::Max($n, 0))
        $ok = ($n -gt 0) -and ($head -like 'HTTP/1.1 200 OK*')
        Write-Check $ok ("Stream MJPEG puerto {0}" -f $StreamPort) ("{0} bytes, cabecera=""{1}""" -f $n, ($head -split "`r`n")[0])
    } catch {
        Write-Check $false ("Stream MJPEG puerto {0}" -f $StreamPort) $_.Exception.Message
    } finally {
        $client.Close()
    }
}

# --- Servidor Moondream2 (opcional, desde la PC) ---
if ($MoondreamUrl) {
    $md = $MoondreamUrl.TrimEnd('/')
    Write-Info ("Probando servidor Moondream2 en {0}" -f $md)
    try {
        $j = (Get-UrlBytes -Url ($md + '/api/health') -Timeout $TimeoutSec).Text | ConvertFrom-Json
        $ok = ($j.loaded -eq $true) -and ([string]$j.status -eq 'ok')
        Write-Check $ok 'GET Moondream2 /api/health' `
            ("loaded={0}, status={1}" -f $j.loaded, $j.status)
    } catch {
        Write-Check $false 'GET Moondream2 /api/health' $_.Exception.Message
    }

    if ($SampleImage) {
        if (-not (Test-Path -LiteralPath $SampleImage)) {
            Write-Check $false 'POST Moondream2 /api/infer/raw' ("no existe la imagen '{0}'" -f $SampleImage)
        } else {
            try {
                $imgPath = (Resolve-Path -LiteralPath $SampleImage).Path
                $img = [System.IO.File]::ReadAllBytes($imgPath)
                $prompt = [uri]::EscapeDataString('describe la imagen en pocas palabras')
                $url = "{0}/api/infer/raw?prompt={1}" -f $md, $prompt
                $r = Invoke-HttpBytes -Url $url -Method 'POST' -Body $img -ContentType 'image/jpeg' -Timeout 180
                $j = ([System.Text.Encoding]::UTF8.GetString($r.Bytes)) | ConvertFrom-Json
                $ans = [string]$j.answer
                $ok = ($r.Status -eq 200) -and ($ans.Trim().Length -gt 0)
                if ($ans.Length -gt 60) { $ans = $ans.Substring(0, 60) + '...' }
                Write-Check $ok 'POST Moondream2 /api/infer/raw' `
                    ("HTTP {0}, answer=""{1}""" -f $r.Status, $ans)
            } catch {
                Write-Check $false 'POST Moondream2 /api/infer/raw' $_.Exception.Message
            }
        }
    }
}

Write-Host ""
$color = if ($script:FailCount -gt 0) { 'Red' } else { 'Green' }
Write-Host ("Resumen: {0} PASS, {1} FAIL" -f $script:PassCount, $script:FailCount) -ForegroundColor $color
if ($script:FailCount -gt 0) { exit 1 }
exit 0
