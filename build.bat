@echo off
REM Build script for LLM Transformer Docker containers (Windows)

echo 🚀 Building LLM Transformer Docker Images...

REM Check if Docker is running
docker info >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ❌ Docker is not running. Please start Docker and try again.
    exit /b 1
)

echo.
echo 📦 Building production image...
docker build -t llm-transformer:latest -f Dockerfile .
if %ERRORLEVEL% NEQ 0 (
    echo ❌ Failed to build production image
    exit /b 1
)
echo ✅ Production image built successfully!

echo.
echo 🔧 Building development image...
docker build -t llm-transformer:dev -f Dockerfile.dev .
if %ERRORLEVEL% NEQ 0 (
    echo ❌ Failed to build development image
    exit /b 1
)
echo ✅ Development image built successfully!

echo.
echo 📋 Docker images:
docker images | findstr llm-transformer

echo.
echo 🎉 All images built successfully!
echo.
echo 📖 Usage:
echo   Development: docker-compose -f docker-compose.dev.yml up
echo   Production:  docker-compose up
echo   With nginx:  docker-compose --profile production up