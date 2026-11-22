# 毎週の自動処理をタスクスケジューラに登録します。
# 使い方：PowerShell でこのフォルダを開き、次を実行
#   powershell -ExecutionPolicy Bypass -File .\register_tasks.ps1
# 削除するとき：
#   Unregister-ScheduledTask -TaskName "keiba-*" -Confirm:$false

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6) -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries

# 土曜・日曜 8:40 に、その日の全レースを予想
$t1 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday,Sunday -At 8:40
$a1 = New-ScheduledTaskAction -Execute "$here\run_auto_predict.bat"
Register-ScheduledTask -TaskName "keiba-auto-predict" -Trigger $t1 -Action $a1 -Settings $settings `
    -Description "競馬：土日の全レースを自動予想" -Force

# 日曜 21:10 に、答え合わせと再学習
$t2 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 21:10
$a2 = New-ScheduledTaskAction -Execute "$here\run_weekly.bat"
Register-ScheduledTask -TaskName "keiba-weekly" -Trigger $t2 -Action $a2 -Settings $settings `
    -Description "競馬：結果の取り込み・答え合わせ・再学習" -Force

# オッズの時系列：金・土 20:00 に翌日の「前日」、土・日 8:20 に「朝」、8:50 から発走30分前・10分前
$t3 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Friday,Saturday -At 20:00
$a3 = New-ScheduledTaskAction -Execute "$here\run_odds.bat" -Argument "odds-snapshot --label prev"
Register-ScheduledTask -TaskName "keiba-odds-prev" -Trigger $t3 -Action $a3 -Settings $settings `
    -Description "競馬：前日のオッズを保存" -Force
$t4 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday,Sunday -At 8:20
$a4 = New-ScheduledTaskAction -Execute "$here\run_odds.bat" -Argument "odds-snapshot --label morning"
Register-ScheduledTask -TaskName "keiba-odds-morning" -Trigger $t4 -Action $a4 -Settings $settings `
    -Description "競馬：当日朝のオッズを保存" -Force
$t5 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday,Sunday -At 8:50
$a5 = New-ScheduledTaskAction -Execute "$here\run_odds.bat" -Argument "odds-watch"
$settingsLong = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -ExecutionTimeLimit (New-TimeSpan -Hours 10) -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries
Register-ScheduledTask -TaskName "keiba-odds-watch" -Trigger $t5 -Action $a5 -Settings $settingsLong `
    -Description "競馬：発走30分前・10分前のオッズを保存" -Force

Write-Host "登録しました。タスクスケジューラの『タスク スケジューラ ライブラリ』で keiba-* を確認できます。"
