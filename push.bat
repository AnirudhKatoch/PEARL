@echo off
cd /d E:\PEARL
set /p msg=Commit message: 
if "%msg%"=="" set msg=Update
git add .
git commit -m "%msg%"
git push
pause
