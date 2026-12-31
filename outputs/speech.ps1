param([switch]$Direct)
$ErrorActionPreference="Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$type=[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$type::AllVoices | Select-Object DisplayName
$speaker=$type::new()
$method=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1} | Select-Object -First 1
$convert=$method.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime])
$i=0
$manifest=if($Direct){"work/v2list.json"}else{"work/list.json"}
foreach($row in (Get-Content $manifest -Encoding UTF8 -Raw | ConvertFrom-Json)){
 $lang=if($Direct -or ($i -ge 120 -and $i -lt 150)){"en-US"}else{"zh-CN"}
 $i++
 $speaker.Voice=$type::AllVoices | Where-Object Language -eq $lang | Select-Object -First 1
 $phrase=if($lang -eq 'zh-CN'){$row.instruction_cn}else{$row.instruction}
 $task=$convert.Invoke($null,@($speaker.SynthesizeTextToStreamAsync($phrase)))
 $stream=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
 $file=[IO.File]::Create("$PWD\work\data\$($row.id).wav")
 $stream.CopyTo($file)
 $file.Dispose()
 $stream.Dispose()
}
