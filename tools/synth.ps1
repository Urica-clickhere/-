$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$null=[Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$await=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1} | Select-Object -First 1
$method=$await.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$s=[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::new()
$voices=[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object {$_.Language -eq 'zh-CN'}
$dir = Join-Path $PSScriptRoot 'runs\synth'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$phrases=@('今天我有点想女儿了','我今天不高兴','等一下让我想想','有人问我要验证码','我想去公园散步','明天早上一起去看花','你还记得我刚才说了什么吗','我小时候很喜欢听戏','今天的天气真好','我想跟你聊聊天')
foreach($voice in $voices){
 $s.Voice=$voice
 $name=($voice.DisplayName -split ' ')[-1]
 for ($i=0; $i -lt $phrases.Count; $i++){
  $task=$method.Invoke($null,@($s.SynthesizeTextToStreamAsync($phrases[$i])))
  if(-not $task.Wait(10000)){throw 'synthesis timeout'}
  $inputStream=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
  $file=[System.IO.File]::Create((Join-Path $dir "$name-$i.wav"))
  try{$inputStream.CopyTo($file)}finally{$file.Dispose();$inputStream.Dispose();$task.Result.Dispose()}
 }
}
$s.Dispose()
Get-ChildItem -LiteralPath $dir | Select-Object -First 4 Name,Length
