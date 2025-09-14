@echo off
REM Fast Docker build script for Windows

echo Starting optimized Docker build...

REM Check if Docker is running
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Docker Desktop is not running or not accessible.
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

REM Enable BuildKit for faster builds
set DOCKER_BUILDKIT=1

echo Using Docker BuildKit for faster builds...

REM Build with cache mount and parallel builds
docker build ^
  --build-arg BUILDKIT_INLINE_CACHE=1 ^
  --cache-from llm-transformer:latest ^
  --tag llm-transformer:latest ^
  --tag llm-transformer:%date:~-4,4%%date:~-10,2%%date:~-7,2%-%time:~0,2%%time:~3,2%%time:~6,2% ^
  .

if %errorlevel% neq 0 (
    echo Build failed! Check the error messages above.
    pause
    exit /b 1
)

echo Build completed successfully!
echo.
echo Available commands:
echo   Production: docker-compose up
echo   Development: docker-compose -f docker-compose.dev.yml up
echo   Background: docker-compose up -d
pause