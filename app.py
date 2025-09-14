from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import json
import os
import threading
import time
from enhanced_transformer import EnhancedTransformer, EnhancedTrainer, SimpleTokenizer, create_training_data

app = Flask(__name__)
CORS(app)

# Global variables to store model state
current_model = None
current_tokenizer = None
training_thread = None
training_status = {
    'is_training': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'current_loss': 0.0,
    'losses': []
}

device = 'cuda' if torch.cuda.is_available() else 'cpu'

@app.route('/api/initialize', methods=['POST'])
def initialize_model():
    """Initialize a new model with given parameters"""
    global current_model, current_tokenizer
    
    try:
        # Add detailed logging
        print(f"Initialize request received. Request data: {request.get_data()}")
        print(f"Content-Type: {request.content_type}")
        
        config = request.json
        if config is None:
            print("Error: No JSON data received")
            return jsonify({
                'success': False,
                'message': 'No JSON data provided'
            }), 400
            
        print(f"Parsed config: {config}")
        
        # Extract parameters
        vocab_size = config.get('vocab_size', 100)
        embed_dim = config.get('embed_dim', 64)
        num_heads = config.get('num_heads', 4)
        num_layers = config.get('num_layers', 2)
        seq_length = config.get('seq_length', 20)
        dropout = config.get('dropout', 0.1)
        training_data = config.get('training_data', '')
        
        # Create tokenizer from training data
        if training_data:
            current_tokenizer = SimpleTokenizer(training_data)
            actual_vocab_size = current_tokenizer.vocab_size
            # Ensure minimum vocab size
            if actual_vocab_size < 10:
                # Add some padding tokens to meet minimum vocab size
                additional_chars = [f'<pad{i}>' for i in range(10 - actual_vocab_size)]
                current_tokenizer.chars.extend(additional_chars)
                current_tokenizer.vocab_size = len(current_tokenizer.chars)
                current_tokenizer.char_to_idx = {ch: i for i, ch in enumerate(current_tokenizer.chars)}
                current_tokenizer.idx_to_char = {i: ch for i, ch in enumerate(current_tokenizer.chars)}
                actual_vocab_size = current_tokenizer.vocab_size
        else:
            # Create a dummy tokenizer
            current_tokenizer = SimpleTokenizer()
            current_tokenizer.chars = [chr(i) for i in range(32, 127)]  # ASCII characters
            current_tokenizer.vocab_size = len(current_tokenizer.chars)
            current_tokenizer.char_to_idx = {ch: i for i, ch in enumerate(current_tokenizer.chars)}
            current_tokenizer.idx_to_char = {i: ch for i, ch in enumerate(current_tokenizer.chars)}
            actual_vocab_size = current_tokenizer.vocab_size
        
        # Create model
        current_model = EnhancedTransformer(
            vocab_size=actual_vocab_size,
            dim=embed_dim,
            n_layers=num_layers,
            n_heads=num_heads,
            max_seq_len=seq_length,
            dropout=dropout
        )
        
        current_model.to(device)
        
        # Verify model and tokenizer compatibility
        print(f"Model vocab size: {current_model.vocab_size}")
        print(f"Tokenizer vocab size: {current_tokenizer.vocab_size}")
        assert current_model.vocab_size == current_tokenizer.vocab_size, "Model and tokenizer vocab sizes must match"
        
        # Calculate total parameters
        total_params = current_model.get_num_params()
        
        return jsonify({
            'success': True,
            'message': 'Model initialized successfully',
            'total_params': total_params,
            'actual_vocab_size': actual_vocab_size,
            'device': device
        })
        
    except Exception as e:
        # Enhanced error logging
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in initialize_model: {str(e)}")
        print(f"Full traceback: {error_details}")
        
        return jsonify({
            'success': False,
            'message': f'Error initializing model: {str(e)}',
            'error_details': error_details
        }), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train the model in a separate thread"""
    global current_model, current_tokenizer, training_thread, training_status
    
    if current_model is None:
        return jsonify({
            'success': False,
            'message': 'Model not initialized'
        }), 400
    
    if training_status['is_training']:
        return jsonify({
            'success': False,
            'message': 'Training already in progress'
        }), 400
    
    try:
        config = request.json
        
        training_data = config.get('training_data', '')
        learning_rate = config.get('learning_rate', 0.001)
        epochs = config.get('epochs', 50)
        batch_size = config.get('batch_size', 4)
        
        if not training_data:
            return jsonify({
                'success': False,
                'message': 'No training data provided'
            }), 400
        
        # Start training in a separate thread
        training_thread = threading.Thread(
            target=_train_model_worker,
            args=(training_data, learning_rate, epochs, batch_size)
        )
        training_thread.start()
        
        return jsonify({
            'success': True,
            'message': 'Training started'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error starting training: {str(e)}'
        }), 500

def _train_model_worker(training_data, learning_rate, epochs, batch_size):
    """Worker function for training the model"""
    global current_model, current_tokenizer, training_status
    
    try:
        print(f"Training worker started: epochs={epochs}, lr={learning_rate}, batch_size={batch_size}")
        
        training_status['is_training'] = True
        training_status['current_epoch'] = 0
        training_status['total_epochs'] = epochs
        training_status['losses'] = []
        
        # Update tokenizer with new training data
        new_tokenizer = SimpleTokenizer(training_data)
        
        # Ensure minimum vocab size and consistency
        if new_tokenizer.vocab_size < 10:
            additional_chars = [f'<pad{i}>' for i in range(10 - new_tokenizer.vocab_size)]
            new_tokenizer.chars.extend(additional_chars)
            new_tokenizer.vocab_size = len(new_tokenizer.chars)
            new_tokenizer.char_to_idx = {ch: i for i, ch in enumerate(new_tokenizer.chars)}
            new_tokenizer.idx_to_char = {i: ch for i, ch in enumerate(new_tokenizer.chars)}
        
        print(f"Tokenizer vocab size: {new_tokenizer.vocab_size}")
        
        # Recreate model with correct vocab size if needed
        if current_model.vocab_size != new_tokenizer.vocab_size:
            print(f"Recreating model with vocab size {new_tokenizer.vocab_size}")
            config = {
                'vocab_size': new_tokenizer.vocab_size,
                'dim': current_model.dim,
                'n_layers': current_model.n_layers,
                'n_heads': current_model.n_heads,
                'max_seq_len': current_model.max_seq_len,
                'dropout': current_model.dropout
            }
            current_model = EnhancedTransformer(**config)
            current_model.to(device)
        
        # Update the global tokenizer
        current_tokenizer = new_tokenizer
        
        # Create training data
        seq_len = current_model.max_seq_len
        inputs, targets = create_training_data(training_data, current_tokenizer, seq_len)
        
        print(f"Created {len(inputs)} training samples with sequence length {seq_len}")
        
        if len(inputs) == 0:
            print("No training data created - stopping training")
            training_status['is_training'] = False
            return
        
        # Create trainer
        trainer = EnhancedTrainer(current_model, device)
        optimizer = trainer.create_optimizer(learning_rate)
        
        print(f"Starting training loop for {epochs} epochs")
        
        # Training loop
        for epoch in range(epochs):
            epoch_losses = []
            
            # Create batches
            num_batches = len(inputs) // batch_size
            if num_batches == 0:
                batch_size = len(inputs)
                num_batches = 1
            
            print(f"Epoch {epoch + 1}/{epochs}: Processing {num_batches} batches")
            
            for i in range(0, len(inputs), batch_size):
                batch_inputs = inputs[i:i+batch_size]
                batch_targets = targets[i:i+batch_size]
                
                # Training step
                loss = trainer.train_step((batch_inputs, batch_targets), optimizer)
                epoch_losses.append(loss)
                
                # Add small delay between batches to reduce CPU intensity
                time.sleep(0.01)
            
            # Update training status
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            training_status['current_epoch'] = epoch + 1
            training_status['current_loss'] = avg_loss
            training_status['losses'].append(avg_loss)
            
            print(f"Epoch {epoch + 1} completed: avg_loss = {avg_loss:.4f}")
            
            # Small delay to prevent overwhelming the system
            time.sleep(0.1)  # Increased from 0.05 to 0.1 for lower CPU usage
        
        print("Training completed successfully")
        
    except Exception as e:
        print(f"Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        training_status['is_training'] = False
        print("Training worker finished")

@app.route('/api/training_status', methods=['GET'])
def get_training_status():
    """Get current training status"""
    try:
        # Add some debug information
        debug_info = {
            'thread_alive': training_thread.is_alive() if training_thread else False,
            'thread_exists': training_thread is not None
        }
        
        response = {
            'success': True,  # Add success field
            **training_status, 
            'debug': debug_info
        }
        print(f"Training status requested: {response}")  # Debug log
        return jsonify(response)
    except Exception as e:
        print(f"Error getting training status: {e}")
        return jsonify({
            'success': False,  # Add success field for error case
            'is_training': False,
            'current_epoch': 0,
            'total_epochs': 0,
            'current_loss': 0.0,
            'losses': [],
            'error': str(e),
            'message': f'Error getting training status: {str(e)}'
        })

@app.route('/api/generate', methods=['POST'])
def generate_text():
    """Generate text using the trained model"""
    global current_model, current_tokenizer
    
    if current_model is None:
        return jsonify({
            'success': False,
            'message': 'Model not initialized'
        }), 400
    
    if current_tokenizer is None:
        return jsonify({
            'success': False,
            'message': 'Tokenizer not available'
        }), 400
    
    try:
        config = request.json
        
        prompt = config.get('prompt', '')
        max_length = config.get('max_length', 30)
        temperature = config.get('temperature', 0.7)
        
        # Encode prompt
        if prompt:
            input_tokens = current_tokenizer.encode(prompt)
            # Ensure input tokens are within vocabulary bounds
            input_tokens = [min(token, current_tokenizer.vocab_size - 1) for token in input_tokens]
        else:
            input_tokens = [0]  # Start with a single token
        
        # Limit sequence length to model's max_seq_len
        if len(input_tokens) > current_model.max_seq_len:
            input_tokens = input_tokens[-current_model.max_seq_len:]
        
        input_ids = torch.tensor([input_tokens], dtype=torch.long, device=device)
        
        # Generate text
        current_model.eval()
        with torch.no_grad():
            try:
                generated_ids = current_model.generate(
                    input_ids,
                    max_new_tokens=max_length,
                    temperature=temperature
                )
            except RuntimeError as e:
                if "mat1 and mat2 shapes cannot be multiplied" in str(e):
                    return jsonify({
                        'success': False,
                        'message': f'Model dimension mismatch. Model vocab size: {current_model.vocab_size}, Tokenizer vocab size: {current_tokenizer.vocab_size}. Please reinitialize the model.'
                    }), 500
                else:
                    raise e
        
        # Decode generated text
        generated_tokens = generated_ids[0].cpu().tolist()
        generated_text = current_tokenizer.decode(generated_tokens)
        
        return jsonify({
            'success': True,
            'generated_text': generated_text,
            'prompt': prompt
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error generating text: {str(e)}'
        }), 500

@app.route('/api/save_model', methods=['POST'])
def save_model():
    """Save model parameters and tokenizer"""
    global current_model, current_tokenizer
    
    if current_model is None:
        return jsonify({
            'success': False,
            'message': 'Model not initialized'
        }), 400
    
    try:
        save_dir = 'saved_model'
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model
        current_model.save_pretrained(save_dir)
        
        # Save tokenizer
        if current_tokenizer:
            current_tokenizer.save(os.path.join(save_dir, 'tokenizer.json'))
        
        return jsonify({
            'success': True,
            'message': f'Model saved to {save_dir}'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error saving model: {str(e)}'
        }), 500

@app.route('/api/load_model', methods=['POST'])
def load_model():
    """Load model parameters and tokenizer"""
    global current_model, current_tokenizer
    
    try:
        save_dir = 'saved_model'
        
        if not os.path.exists(save_dir):
            return jsonify({
                'success': False,
                'message': 'No saved model found'
            }), 400
        
        # Load model
        current_model = EnhancedTransformer.from_pretrained(save_dir)
        current_model.to(device)
        
        # Load tokenizer
        tokenizer_path = os.path.join(save_dir, 'tokenizer.json')
        if os.path.exists(tokenizer_path):
            current_tokenizer = SimpleTokenizer.load(tokenizer_path)
        
        total_params = current_model.get_num_params()
        
        return jsonify({
            'success': True,
            'message': 'Model loaded successfully',
            'total_params': total_params,
            'vocab_size': current_model.vocab_size
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error loading model: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Simple health check endpoint"""
    return jsonify({
        'success': True,
        'status': 'healthy',
        'server': 'Enhanced Transformer API',
        'device': device,
        'model_initialized': current_model is not None
    })

@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    """Get current model information"""
    global current_model, current_tokenizer
    
    if current_model is None:
        return jsonify({
            'success': True,
            'message': 'No model initialized',
            'model_initialized': False,
            'device': device,
            'server_status': 'running'
        })
    
    info = {
        'success': True,
        'model_initialized': True,
        'vocab_size': current_model.vocab_size,
        'embed_dim': current_model.dim,
        'num_layers': current_model.n_layers,
        'num_heads': current_model.n_heads,
        'max_seq_len': current_model.max_seq_len,
        'dropout': current_model.dropout,
        'total_params': current_model.get_num_params(),
        'device': device,
        'has_tokenizer': current_tokenizer is not None,
        'server_status': 'running'
    }
    
    return jsonify(info)

@app.route('/')
def index():
    """Serve the main HTML page"""
    try:
        return send_from_directory('.', 'frontend.html')
    except FileNotFoundError:
        return "<h1>Frontend file not found. Please ensure frontend.html is in the same directory as app.py</h1>", 404

if __name__ == '__main__':
    print("Starting Enhanced Transformer API Server...")
    print(f"Device: {device}")
    print("Server will be available at http://localhost:5000")
    
    # Set thread limits for lower CPU usage
    torch.set_num_threads(2)
    
    # Run with reduced debug overhead
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)