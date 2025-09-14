@echo off
echo Docker Container Resource Monitoring
echo ======================================

REM Check if container is running
docker ps --filter \"name=llm-transformer-dev\" --format \"table {{.Names}}\\t{{.Status}}\\t{{.Ports}}\"
echo.

REM Get container stats
echo Real-time Resource Usage:
echo Press Ctrl+C to stop monitoring
echo.
docker stats llm-transformer-dev