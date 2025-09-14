#!/bin/bash

# Fast Docker build script with optimizations

echo \"Starting optimized Docker build...\"

# Enable BuildKit for faster builds
export DOCKER_BUILDKIT=1

# Build with cache mount and parallel builds
docker build \n  --build-arg BUILDKIT_INLINE_CACHE=1 \n  --cache-from llm-transformer:latest \n  --tag llm-transformer:latest \n  --tag llm-transformer:$(date +%Y%m%d-%H%M%S) \n  .

echo \"Build completed!\"
echo \"Run with: docker-compose up\"
echo \"Or run dev with: docker-compose -f docker-compose.dev.yml up\"