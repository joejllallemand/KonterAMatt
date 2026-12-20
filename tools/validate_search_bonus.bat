@echo off
rem Validation of the search head start (PRIOR_BONUS, see SEARCH_NOISE.md).
rem Runs all tests one after the other at low CPU priority. Results: validation\
rem
rem   Pause:    tools\stop_validation.bat   (or close this window / Ctrl+C)
rem   Continue: run this file again - finished deals are kept, it carries on where it stopped.
setlocal
cd /d "%~dp0.."
set PY=.venv\Scripts\python.exe
if "%OUT%"=="" set OUT=validation
if "%DEALS%"=="" set DEALS=20000
if "%RETRY_WAIT%"=="" set RETRY_WAIT=31
set STOP=%OUT%\STOP
set PYTHONIOENCODING=utf-8
if not exist %OUT% mkdir %OUT%
if exist %STOP% del %STOP%

set NET=checkpoints\best.pt
set BEL=checkpoints\belief.pt
rem Networks on the GPU when there is one (~1.7x faster, same results); game logic stays on the CPU
%PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" && set DEVICE=cuda|| set DEVICE=cpu
echo Networks run on: %DEVICE%

rem 1) Replay of the J-diamonds position (~30 min, restarts from scratch if interrupted)
if not exist %OUT%\replay.done (
  echo [%time%] Replay of the bad-move position ...
  start "" /b /wait /belownormal %PY% tools\replay_search_noise.py > %OUT%\replay.txt 2>&1
  if errorlevel 1 ( echo Replay failed or interrupted, see %OUT%\replay.txt & goto :end )
  echo ok> %OUT%\replay.done
)
if exist %STOP% goto :stopped

rem 2) Strength tests: bonus vs no bonus, same cards, seats swapped (resumable).
rem    The list is in %OUT%\queue.txt (lines "bonus worlds deals", # = comment). It is re-read
rem    after every test, so it can be edited safely while a test is running.
set QUEUE=%OUT%\queue.txt
if not exist %QUEUE% (
  > %QUEUE% echo # bonus worlds deals   - one strength test per line, run top to bottom
  >> %QUEUE% echo 0.2 100 %DEALS%
  >> %QUEUE% echo 0.2 30 %DEALS%
)
:next_test
set NEXT=
for /f "usebackq eol=# tokens=1-3" %%a in ("%QUEUE%") do (
  if not defined NEXT if not exist %OUT%\strength_b%%a_w%%b.done set NEXT=%%a %%b %%c
)
if not defined NEXT goto :all_done
call :strength %NEXT% || goto :end
if exist %STOP% goto :stopped
goto :next_test
:all_done
echo [%time%] All tests in %QUEUE% finished. Results in %OUT%\
goto :end

:strength
rem %1 = bonus, %2 = worlds, %3 = deals
set NAME=strength_b%1_w%2
if exist %OUT%\%NAME%.done exit /b 0
set TRIES=0
:strength_run
echo [%time%] Strength test bonus %1 vs 0, %2 worlds, %3 deals on %DEVICE%  (log: %OUT%\%NAME%.log)
start "" /b /wait /belownormal %PY% -m konter.rl.eval_bots ^
  --a search:%NET%:%2~%1@%BEL% --b search:%NET%:%2~0@%BEL% --deals %3 ^
  --save %OUT%\%NAME%.jsonl --stop-file %STOP% --device %DEVICE% ^
  --decision-log %OUT%\%NAME%.decisions.jsonl >> %OUT%\%NAME%.log 2>&1
set RC=%errorlevel%
if %RC%==0 goto :strength_ok
if %RC%==3 goto :stopped
if exist %STOP% goto :stopped
rem Crash (e.g. a graphics driver reset): finished deals are saved, so just start again.
rem After 3 crashes during one test on the GPU, continue on the CPU; after 3 more, give up.
set /a TRIES+=1
if %TRIES% LSS 3 goto :strength_retry
if /i "%DEVICE%"=="cpu" ( echo   failed 3 times, see %OUT%\%NAME%.log & exit /b 1 )
echo   GPU failed 3 times - continuing on the CPU
set DEVICE=cpu
set TRIES=0
:strength_retry
echo   crashed (exit code %RC%), restarting in %RETRY_WAIT% s - finished deals are kept
echo [%date% %time%] runner: crash (exit code %RC%), restart %TRIES% >> %OUT%\%NAME%.log
ping -n %RETRY_WAIT% 127.0.0.1 >nul
if exist %STOP% goto :stopped
goto :strength_run
:strength_ok
echo ok> %OUT%\%NAME%.done
type %OUT%\%NAME%.log | findstr /b /c:"search:"
exit /b 0

:stopped
echo [%time%] Paused. Run tools\validate_search_bonus.bat again to continue.
exit /b 1

:end
endlocal
