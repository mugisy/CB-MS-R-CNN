# Windows equivalent (current session only).
$env:PYTHONPATH = "$env:PYTHONPATH;$($PWD.Path)\configs\sidewalk"
Write-Host "PYTHONPATH += $($PWD.Path)\configs\sidewalk"