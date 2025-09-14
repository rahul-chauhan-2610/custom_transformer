#!/usr/bin/env python3
"""
Setup and run script for the Enhanced Tiny Language Model
"""

import subprocess
import sys
import os
import webbrowser
import time

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False

def start_server():
    """Start the Flask server"""
    print("Starting Flask server...")
    try:
        import app
        print("✓ Server modules loaded successfully!")
        return True
    except ImportError as e:
        print(f"✗ Error importing server modules: {e}")
        return False

def main():
    print("=" * 60)
    print("🤖 Enhanced Tiny Language Model Setup")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists("app.py"):
        print("✗ Error: app.py not found. Please run this script from the correct directory.")
        return
    
    # Install requirements
    if not install_requirements():
        print("Setup failed. Please install requirements manually.")
        return
    
    # Test imports
    if not start_server():
        print("Setup failed. Please check the error messages above.")
        return
    
    print("\n" + "=" * 60)
    print("🎉 Setup completed successfully!")
    print("=" * 60)
    print("\nTo start the application:")
    print("1. Run: python app.py")
    print("2. Open frontend.html in your browser")
    print("3. Or visit: http://localhost:5000")
    print("\n🚀 Improvements in this Enhanced Transformer:")
    print("   • RMSNorm instead of LayerNorm (faster)")
    print("   • SwiGLU activation (better for language modeling)")
    print("   • Rotary Position Embeddings (RoPE)")
    print("   • Multi-Query Attention (memory efficient)")
    print("   • Gradient clipping & learning rate scheduling")
    print("   • Better weight initialization")
    print("   • Parameter saving/loading")

if __name__ == "__main__":
    main()