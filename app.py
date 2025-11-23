from flask import Flask, request, jsonify, render_template
from agent_controller import AgentController
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)
agent_controller = AgentController()

# Store conversation sessions (in production, use Redis or database)
sessions = {}

@app.route('/')
def index():
    """Render the chat interface"""
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """
    Handle chat requests
    Expected JSON format:
    {
        "session_id": "unique_session_id",
        "message": "user message"
    }
    """
    try:
        data = request.json
        session_id = data.get('session_id', 'default')
        user_message = data.get('message', '')
        
        # Initialize session if not exists
        if session_id not in sessions:
            sessions[session_id] = []
        
        # Add user message to conversation
        sessions[session_id].append({
            "role": "user",
            "content": user_message
        })
        
        # Get agent response
        response = agent_controller.get_response(sessions[session_id])
        
        # Add assistant response to conversation
        sessions[session_id].append(response)
        
        return jsonify({
            "success": True,
            "response": response['content'],
            "agent": response.get('memory', {}).get('agent', 'unknown')
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/reset', methods=['POST'])
def reset():
    """Reset conversation for a session"""
    try:
        data = request.json
        session_id = data.get('session_id', 'default')
        
        if session_id in sessions:
            sessions[session_id] = []
        
        return jsonify({
            "success": True,
            "message": "Session reset successfully"
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/history', methods=['GET'])
def get_history():
    """Get conversation history for a session"""
    try:
        session_id = request.args.get('session_id', 'default')
        
        if session_id not in sessions:
            sessions[session_id] = []
        
        return jsonify({
            "success": True,
            "history": sessions[session_id]
        })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=int(os.getenv('PORT', 5000)),
        debug=os.getenv('DEBUG', 'False').lower() == 'true'
    )
