@echo off
cd /d D:\PEARL

git add -A
git commit -m "Update %date% %time%" >nul

git pull --rebase
if errorlevel 1 (
  git rebase --abort
  echo.
  echo *** Pull failed: conflict with changes made on GitHub. Nothing was pushed.
  echo *** Your local files are unchanged. Run "git status" in D:\PEARL to see what clashes.
  pause
  exit /b 1
)

git push
if errorlevel 1 (
  echo.
  echo *** Push failed. Nothing was uploaded.
  pause
  exit /b 1
)

exit