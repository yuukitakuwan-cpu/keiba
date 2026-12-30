# JV-Link（JRA-VAN Data Lab.）からデータを受け取り、レコードをそのままファイルに書き出す。
# JV-Link は32ビット専用なので、32ビット版 PowerShell で実行する（keiba/jravan/download.py から呼ばれる）:
#   C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe -ExecutionPolicy Bypass -File jvlink_dump.ps1 `
#       -DataSpec RACE -FromTime 20210101000000 -Option 4 -OutFile data\jravan\raw\RACE.txt
#
# Option: 1=通常（差分） 2=今週 3=セットアップ（ダイアログあり） 4=分割セットアップ（ダイアログなし）
# 出力：1行1レコード（Shift_JIS のまま）。進み具合は標準出力に1行ずつ書く。
param(
    [Parameter(Mandatory = $true)][string]$DataSpec,
    [Parameter(Mandatory = $true)][string]$FromTime,
    [int]$Option = 1,
    [Parameter(Mandatory = $true)][string]$OutFile,
    [string]$Sid = "UNKNOWN",
    [int]$Realtime = 0,  # 1 のときは速報系（JVRTOpen）。FromTime にレースキー等を渡す
    [string]$Keep = ""   # 書き出すレコード種別（例 "RA,SE,HR"）。空なら全部
)
$ErrorActionPreference = "Stop"
if ([Environment]::Is64BitProcess) { Write-Output "ERROR 32ビット版 PowerShell で実行してください"; exit 2 }

$jv = New-Object -ComObject JVDTLab.JVLink
$rc = $jv.JVInit($Sid)
if ($rc -ne 0) { Write-Output "ERROR JVInit=$rc"; exit 3 }

$readCount = 0; $dlCount = 0; $lastTs = ""
if ($Realtime -eq 1) {
    $rc = $jv.JVRTOpen($DataSpec, $FromTime)
} else {
    $rc = $jv.JVOpen($DataSpec, $FromTime, $Option, [ref]$readCount, [ref]$dlCount, [ref]$lastTs)
}
if ($rc -eq -1) { Write-Output "NODATA"; $jv.JVClose() | Out-Null; exit 0 }
if ($rc -lt 0) { Write-Output "ERROR JVOpen=$rc"; $jv.JVClose() | Out-Null; exit 4 }
Write-Output "OPEN files=$readCount download=$dlCount last=$lastTs"

# ダウンロードが終わるまで待つ（JVStatus = ダウンロード済みファイル数）
if ($Realtime -ne 1 -and $dlCount -gt 0) {
    $prev = -1
    while ($true) {
        $st = $jv.JVStatus()
        if ($st -lt 0) { Write-Output "ERROR JVStatus=$st"; $jv.JVClose() | Out-Null; exit 5 }
        if ($st -ne $prev) { Write-Output "DOWNLOAD $st/$dlCount"; $prev = $st }
        if ($st -ge $dlCount) { break }
        Start-Sleep -Milliseconds 500
    }
}

$dir = Split-Path -Parent $OutFile
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
$enc = [System.Text.Encoding]::GetEncoding(932)
$fs = New-Object System.IO.FileStream($OutFile, [System.IO.FileMode]::Create)
$keepSet = @{}
foreach ($k in ($Keep -split ",")) { if ($k.Trim()) { $keepSet[$k.Trim()] = $true } }
$n = 0; $files = 0; $skipped = 0
try {
    while ($true) {
        $buff = ""; $size = 110000; $fname = ""
        $r = $jv.JVRead([ref]$buff, [ref]$size, [ref]$fname)
        if ($r -gt 0 -and $keepSet.Count -gt 0 -and -not $keepSet.ContainsKey($buff.Substring(0, 2))) {
            $skipped++
        } elseif ($r -gt 0) {
            $b = $enc.GetBytes($buff.TrimEnd("`r", "`n", "`0"))
            $fs.Write($b, 0, $b.Length); $fs.WriteByte(13); $fs.WriteByte(10)
            $n++
            if ($n % 20000 -eq 0) { Write-Output "READ $n" }
        } elseif ($r -eq -1) {
            $files++   # ファイルの切り替わり
        } elseif ($r -eq 0) {
            break      # 全部読んだ
        } elseif ($r -eq -3) {
            Start-Sleep -Milliseconds 300   # ダウンロード中
        } else {
            Write-Output "ERROR JVRead=$r file=$fname"; break
        }
    }
} finally {
    $fs.Close()
    $jv.JVClose() | Out-Null
}
Write-Output "DONE records=$n skipped=$skipped files=$files last=$lastTs"
