@echo off
setlocal
chcp 65001 >nul
title Streamlit - mlops26
cd /d "%~dp0" || goto missing
if not exist "streamlit_app\app.py" goto missing
if not exist "streamlit_app\launch.py" goto missing
echo Запуск Streamlit. Оставьте это окно открытым.
set "PYTHONUTF8=1"
for %%P in ("streamlit_app\.venv\Scripts\python.exe" "C:\Python314\python.exe" "python.exe") do (
    "%%~P" -c "import importlib.util as u; assert all(u.find_spec(n) for n in ('streamlit','pandas','numpy','plotly'))" >nul 2>nul
    if not errorlevel 1 (
        set "APP_PYTHON=%%~P"
        goto run
    )
)
echo Не найден Python с установленными зависимостями. Проверьте раздел Streamlit в README.md.
goto failed

:run
"%APP_PYTHON%" -B -u "streamlit_app\launch.py"
if errorlevel 1 goto failed
exit /b 0

:missing
echo Не найдены файлы приложения. Распакуйте весь архив и запустите run_streamlit.cmd из папки проекта.
:failed
echo Запуск не удался. Скопируйте сообщение из этого окна.
pause
exit /b 1
