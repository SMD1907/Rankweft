@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "HUB_PYTHON=%CD%\.venv-cuda\Scripts\python.exe"
if not "%~1"=="" goto explicit_config

set "HUB_CONFIG=%CD%\model-hub.windows.json"
if exist "%HUB_CONFIG%" goto launch
copy /-Y "%CD%\config\model-hub.windows.example.json" "%HUB_CONFIG%" >nul
if errorlevel 1 goto failed
echo Created "%HUB_CONFIG%". Set server.host and server.api_token for LAN access.
goto launch

:explicit_config
set "HUB_CONFIG=%~f1"
if exist "%HUB_CONFIG%" goto launch
>&2 echo Config not found: "%HUB_CONFIG%"
goto failed

:launch
if exist "%HUB_PYTHON%" goto start
>&2 echo CUDA environment not found: "%HUB_PYTHON%"
>&2 echo See docs\windows-cuda.md for setup.
goto failed

:start
"%HUB_PYTHON%" -u -m hub_runtime.app --config "%HUB_CONFIG%" --embedding-backend cuda
set "HUB_EXIT=%ERRORLEVEL%"
popd
exit /b %HUB_EXIT%

:failed
popd
exit /b 1
