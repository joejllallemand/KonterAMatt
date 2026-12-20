@echo off
rem Pauses tools\validate_search_bonus.bat: the running test saves its results and ends
rem within a minute or two. Run validate_search_bonus.bat again later to continue.
cd /d "%~dp0.."
if not exist validation mkdir validation
echo stop> validation\STOP
echo Stop requested - the validation ends after the deals currently being played.
