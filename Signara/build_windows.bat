@echo off
setlocal EnableExtensions

pushd "%~dp0" >nul

echo ============================================
echo  Signara - Windows build
echo ============================================
echo.

REM Prefer the Windows Python launcher, but also support a Python executable
REM that has been added directly to PATH.
where py >nul 2>&1
if not errorlevel 1 (
    set "PYTHON=py -3"
) else (
    set "PYTHON=python"
)

%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found. Install Python 3.10+ and try again.
    goto :failure
)

for %%F in (app.py requirements.txt version_info.txt assets\icon.ico) do (
    if not exist "%%~F" (
        echo ERROR: Required build file not found: %%~F
        goto :failure
    )
)

echo [1/4] Installing dependencies...
%PYTHON% -m pip install --disable-pip-version-check --upgrade pip
if errorlevel 1 (
    echo ERROR: pip or its upgrade failed.
    goto :failure
)

%PYTHON% -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency install failed.
    goto :failure
)

echo [2/4] Installing PyInstaller...
%PYTHON% -m pip install --disable-pip-version-check pyinstaller
if errorlevel 1 (
    echo ERROR: PyInstaller install failed.
    goto :failure
)

echo [3/4] Running test suite before packaging...
%PYTHON% -m unittest discover -s tests -v
if errorlevel 1 (
    echo.
    echo WARNING: Tests failed. Build will continue, but review the failures above.
    echo Press any key to continue anyway, or Ctrl+C to abort.
    pause
)

echo [4/4] Building Signara.exe ...
REM Invoke PyInstaller as a Python module so it does not need to be on PATH.
REM Bundle assets because the app uses the icon at runtime as well as for the
REM Windows executable metadata.
REM --collect-all PySide6 ensures Qt plugins and platform libraries are present.
%PYTHON% -m PyInstaller --noconfirm --clean --windowed --onefile ^
    --name Signara ^
    --icon assets\icon.ico ^
    --version-file version_info.txt ^
    --add-data "assets;assets" ^
    --collect-all PySide6 ^
    --collect-submodules src ^
    --collect-submodules ui ^
    app.py

if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    goto :failure
)

if not exist "dist\Signara.exe" (
    echo ERROR: PyInstaller completed without creating dist\Signara.exe.
    goto :failure
)

echo.
echo ============================================
echo  Build complete: dist\Signara.exe
echo  This exe runs standalone: no Python install,
echo  no internet connection, and no account needed.
echo ============================================

echo [5/5] Building Windows installer...
call "%~dp0build_installer.bat" -nopause
if errorlevel 1 (
    echo.
    echo WARNING: The application was built, but the installer was not created.
    echo Install Inno Setup 6 and run build_installer.bat separately.
)

if /I not "%~1"=="-nopause" pause
popd >nul
exit /b 0

:failure
if /I not "%~1"=="-nopause" pause
popd >nul
exit /b 1
