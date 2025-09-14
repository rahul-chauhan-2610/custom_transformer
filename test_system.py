#!/usr/bin/env python3
"""
Quick test script to verify the enhanced transformer system works properly
"""

import requests
import json
import time

# Test the system
def test_system():
    base_url = "http://localhost:5000"
    
    print("🧪 Testing Enhanced Transformer System...")
    
    # Test 1: Check if server is running
    try:
        response = requests.get(f"{base_url}/")
        print("✅ Server is running and accessible")
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running. Please start with: python app.py")
        return False
    
    # Test 2: Initialize model
    print("\n📋 Testing model initialization...")
    init_data = {
        "vocab_size": 50,
        "embed_dim": 64,
        "num_heads": 4,
        "num_layers": 2,
        "seq_length": 20,
        "dropout": 0.1,
        "training_data": "Hello world! This is a test of the enhanced transformer system."
    }
    
    try:
        response = requests.post(f"{base_url}/api/initialize", json=init_data)
        result = response.json()
        if result.get('success'):
            print(f"✅ Model initialized successfully with {result.get('total_params', 0)} parameters")
        else:
            print(f"❌ Model initialization failed: {result.get('message', 'Unknown error')}")
            return False
    except Exception as e:
        print(f"❌ Error during initialization: {e}")
        return False
    
    # Test 3: Quick training
    print("\n🏃 Testing training...")
    train_data = {
        "training_data": "The quick brown fox jumps over the lazy dog. Hello world!",
        "learning_rate": 0.01,
        "epochs": 3,
        "batch_size": 2
    }
    
    try:
        response = requests.post(f"{base_url}/api/train", json=train_data)
        result = response.json()
        if result.get('success'):
            print("✅ Training started successfully")
            
            # Wait for training to complete
            for _ in range(10):  # Wait up to 10 seconds
                time.sleep(1)
                status_response = requests.get(f"{base_url}/api/training_status")
                status = status_response.json()
                if not status.get('is_training'):
                    print("✅ Training completed")
                    break
            else:
                print("⏳ Training is still in progress...")
        else:
            print(f"❌ Training failed: {result.get('message', 'Unknown error')}")
    except Exception as e:
        print(f"❌ Error during training: {e}")
    
    # Test 4: Text generation
    print("\n💬 Testing text generation...")
    gen_data = {
        "prompt": "Hello",
        "max_length": 10,
        "temperature": 0.8
    }
    
    try:
        response = requests.post(f"{base_url}/api/generate", json=gen_data)
        result = response.json()
        if result.get('success'):
            generated = result.get('generated_text', '')
            print(f"✅ Text generation successful: '{generated[:50]}...'")
        else:
            print(f"❌ Text generation failed: {result.get('message', 'Unknown error')}")
    except Exception as e:
        print(f"❌ Error during generation: {e}")
    
    print("\n🎉 System test completed!")
    return True

if __name__ == "__main__":
    test_system()