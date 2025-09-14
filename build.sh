#!/bin/bash

# Build script for LLM Transformer Docker containers

set -e

echo "🚀 Building LLM Transformer Docker Images..."

# Function to print colored output
print_status() {
    echo -e "\n\033[1;34m$1\033[0m\n"
}

print_success() {
    echo -e "\n\033[1;32m$1\033[0m\n"
}

print_error() {
    echo -e "\n\033[1;31m$1\033[0m\n"
}

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    print_error "❌ Docker is not running. Please start Docker and try again."
    exit 1
fi

# Build production image
print_status "📦 Building production image..."
docker build -t llm-transformer:latest -f Dockerfile .

if [ $? -eq 0 ]; then
    print_success "✅ Production image built successfully!"
else
    print_error "❌ Failed to build production image"
    exit 1
fi

# Build development image
print_status "🔧 Building development image..."
docker build -t llm-transformer:dev -f Dockerfile.dev .

if [ $? -eq 0 ]; then
    print_success "✅ Development image built successfully!"
else
    print_error "❌ Failed to build development image"
    exit 1
fi

# Show built images
print_status "📋 Docker images:"
docker images | grep llm-transformer

print_success "🎉 All images built successfully!"
print_status "📖 Usage:"
echo "  Development: docker-compose -f docker-compose.dev.yml up"
echo "  Production:  docker-compose up"
echo "  With nginx:  docker-compose --profile production up"