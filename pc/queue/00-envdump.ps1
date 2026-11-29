Get-ChildItem env: | ForEach-Object { "$($_.Name)=$($_.Value)" } | Out-File C:\Users\user\Desktop\Projects\Avaz\logs\env-logon.txt -Encoding utf8
'JOB-DONE'
