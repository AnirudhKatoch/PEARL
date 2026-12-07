@echo off
cd /d D:\PEARL
git rm -r --cached . -q
git add -A
git commit -m "Update %date% %time%"
git push --force