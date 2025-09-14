@echo off
echo Checking Docker Desktop status...

REM Check if Docker Desktop is running
echo.
echo === Docker Version ===
docker --version
if %errorlevel% neq 0 (
    echo ERROR: Docker command not found. Please ensure Docker Desktop is installed.
    goto :end
)

echo.
echo === Docker System Info ===
docker system info
if %errorlevel% neq 0 (
    echo ERROR: Cannot connect to Docker daemon.
    echo.
    echo SOLUTIONS:
    echo 1. Start Docker Desktop from Start Menu
    echo 2. Wait for Docker Desktop to fully start ^(check system tray^)
    echo 3. Ensure Docker Desktop is running in Windows containers mode ^(or Linux containers if preferred^)
    echo 4. Try restarting Docker Desktop
    echo 5. Check if Windows features like Hyper-V or WSL2 are enabled
    goto :end
)

echo.
echo === Docker Images ===
docker images

echo.
echo === Docker Containers ===
docker ps -a

echo.
echo === Available Docker Compose Files ===
if exist docker-compose.yml echo Found: docker-compose.yml
if exist docker-compose.dev.yml echo Found: docker-compose.dev.yml

echo.
echo Docker Desktop appears to be running correctly!
echo You can now run: docker-compose up --build

:end
pause