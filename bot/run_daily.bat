@echo off
REM ATLAS - rebalanceo diario automatico (Task Scheduler)
cd /d D:\ATLAS\bot
echo ================================================== >> "D:\ATLAS\experiments\daily_run.log"
"D:\ATLAS\envs\atlas\python.exe" -u "D:\ATLAS\bot\run_live.py" --live >> "D:\ATLAS\experiments\daily_run.log" 2>&1
