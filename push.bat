@echo off
cd /d D:\PEARL
set /p MSG=Commit message:
git add -A
git commit -m "%MSG%"
git pull --rebase
git push