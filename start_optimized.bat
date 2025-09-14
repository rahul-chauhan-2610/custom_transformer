@echo off
echo Starting LLM Transformer with CPU optimization...

REM Stop any existing containers
docker-compose -f docker-compose.dev.yml down

REM Start with resource limits
echo Building and starting optimized container...
docker-compose -f docker-compose.dev.yml up --build -d

REM Wait for startup
echo Waiting for container to start...
timeout /t 10 /nobreak > nul

REM Show status
echo.
echo Container Status:
docker ps --filter \"name=llm-transformer-dev\" --format \"table {{.Names}}\\t{{.Status}}\\t{{.Ports}}\"

echo.
echo Application should be available at: http://localhost:5000
echo To monitor resources: .\\monitor_resources.bat
echo To view logs: docker-compose -f docker-compose.dev.yml logs -f
echo To stop: docker-compose -f docker-compose.dev.yml down

pause