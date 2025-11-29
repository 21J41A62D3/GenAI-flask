from flask import Flask, request, jsonify, render_template
from model import llama3_response, granite_response, mixtral_response
import time

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    message = data.get('message', '')
    model = data.get('model', 'llama3')
    
    start_time = time.time()
    
    try:
        if model == 'llama3':
            result = llama3_response("You are a helpful assistant who provides concise and accurate answers", message)
        elif model == 'granite':
            result = granite_response("You are a helpful assistant who provides concise and accurate answers", message)
        elif model == 'mixtral':
            result = mixtral_response("You are a helpful assistant who provides concise and accurate answers", message)
        else:
            return jsonify({"error": "Invalid model selected"})
        
        duration = time.time() - start_time
        
        return jsonify({
            "response": result.response,
            "summary": result.summary,
            "sentiment": result.sentiment,
            "duration": duration
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
