@echo off
cd /d D:\PEARL
set "MSG="
set /p MSG=Commit message (Enter = date and time):
if "%MSG%"=="" set "MSG=Update %date% %time%"
git add -A
git commit -m "%MSG%"
git pull --rebase
git push
pause