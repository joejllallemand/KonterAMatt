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

rem 2) Strength tests: bonus vs no bonus, same cards, seats swapped (resumable)
call :strength 0.2 100 %DEALS% || goto :end
call :strength 0.2 30  %DEALS% || goto :end
call :strength 0.1 100 %DEALS% || goto :end
call :strength 0.3 100 %DEALS% || goto :end
echo [%time%] All validation runs finished. Results in %OUT%\
goto :end

:strength
rem %1 = bonus, %2 = worlds, %3 = deals
set NAME=strength_b%1_w%2
if exist %OUT%\%NAME%.done exit /b 0
echo [%time%] Strength test bonus %1 vs 0, %2 worlds, %3 deals  (log: %OUT%\%NAME%.log)
start "" /b /wait /belownormal %PY% -m konter.rl.eval_bots ^
  --a search:%NET%:%2~%1@%BEL% --b search:%NET%:%2~0@%BEL% --deals %3 ^
  --save %OUT%\%NAME%.jsonl --stop-file %STOP% --device %DEVICE% >> %OUT%\%NAME%.log 2>&1
if errorlevel 3 goto :stopped
if errorlevel 1 ( echo   failed, see %OUT%\%NAME%.log & exit /b 1 )
echo ok> %OUT%\%NAME%.done
type %OUT%\%NAME%.log | findstr /b /c:"search:"
exit /b 0

:stopped
echo [%time%] Paused. Run tools\validate_search_bonus.bat again to continue.
exit /b 1

:end
endlocal
