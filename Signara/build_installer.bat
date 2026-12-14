@echo off
setlocal EnableExtensions

pushd "%~dp0" >nul

echo ============================================
echo  Signara - Windows installer build
echo ============================================
echo.

if not exist "dist\Signara.exe" (
    echo ERROR: dist\Signara.exe was not found. Run build_windows.bat first.
    goto :failure
)

set "ISCC="
where iscc >nul 2>&1
if not errorlevel 1 set "ISCC=iscc"

if not defined ISCC (
    for %%P in (
        "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
        "%ProgramFiles%\Inno Setup 6\ISCC.exe"
        "%ProgramFiles(x86)%\Inno Setup 5\ISCC.exe"
        "%ProgramFiles%\Inno Setup 5\ISCC.exe"
    ) do (
        if exist %%~P set "ISCC=%%~P"
    )
)

if not defined ISCC (
    echo ERROR: Inno Setup Compiler ^(ISCC.exe^) was not found.
    echo Install Inno Setup 6, then rerun this script:
    echo   https://jrsoftware.org/isdl.php
    goto :failure
)

if not exist "Signara.iss" (
    echo ERROR: Signara.iss was not found.
    goto :failure
)

if not exist "assets\icon.ico" (
    echo ERROR: assets\icon.ico was not found.
    goto :failure
)

if not exist "..\LICENSE" (
    echo ERROR: The repository LICENSE file was not found.
    goto :failure
)

if not exist "installer" mkdir "installer"

echo Compiling installer...
"%ISCC%" "Signara.iss"
if errorlevel 1 (
    echo ERROR: Inno Setup failed to create the installer.
    goto :failure
)

if not exist "installer\Signara-Setup-5.3.0.exe" (
    echo ERROR: The installer was not created.
    goto :failure
)

echo.
echo ============================================
echo  Installer complete: installer\Signara-Setup-5.3.0.exe
echo ============================================
if /I not "%~1"=="-nopause" pause
popd >nul
exit /b 0

:failure
if /I not "%~1"=="-nopause" pause
popd >nul
exit /b 1
