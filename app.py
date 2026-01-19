#!/usr/bin/env python3
"""
Web Interface for Video Generator
Flask web application for easy video generation with head motion.
"""

from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for
import os
import uuid
import threading
from werkzeug.utils import secure_filename
import time
from datetime import datetime

from generate_video import VideoGenerator

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global variables for job tracking
jobs = {}
# Initialize with default settings (can be configured via environment variables)
USE_LIVEPORTRAIT = os.environ.get('USE_LIVEPORTRAIT', 'false').lower() == 'true'
LIVEPORTRAIT_PATH = os.environ.get('LIVEPORTRAIT_PATH', None)
DEVICE = os.environ.get('DEVICE', 'cuda')

video_generator = VideoGenerator(
    use_liveportrait=USE_LIVEPORTRAIT,
    liveportrait_path=LIVEPORTRAIT_PATH,
    device=DEVICE
)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3', 'flac', 'aac', 'ogg', 'm4a'}

def allowed_file(filename, allowed_extensions):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def generate_video_async(job_id, image_path, audio_path, output_path, fps, duration):
    """Async video generation function."""
    try:
        jobs[job_id]['status'] = 'processing'
        jobs[job_id]['progress'] = 0
        
        success = video_generator.generate_video(
            image_path, audio_path, output_path, fps, duration
        )
        
        if success:
            jobs[job_id]['status'] = 'completed'
            jobs[job_id]['progress'] = 100
            jobs[job_id]['output_file'] = output_path
        else:
            jobs[job_id]['status'] = 'failed'
            jobs[job_id]['error'] = 'Video generation failed'
            
    except Exception as e:
        jobs[job_id]['status'] = 'failed'
        jobs[job_id]['error'] = str(e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'image' not in request.files or 'audio' not in request.files:
        return jsonify({'error': 'Both image and audio files are required'}), 400
    
    image_file = request.files['image']
    audio_file = request.files['audio']
    
    if image_file.filename == '' or audio_file.filename == '':
        return jsonify({'error': 'No files selected'}), 400
    
    # Validate file types
    if not allowed_file(image_file.filename, ALLOWED_IMAGE_EXTENSIONS):
        return jsonify({'error': 'Invalid image file type'}), 400
    
    if not allowed_file(audio_file.filename, ALLOWED_AUDIO_EXTENSIONS):
        return jsonify({'error': 'Invalid audio file type'}), 400
    
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
    # Save uploaded files
    image_filename = secure_filename(f"{job_id}_image.{image_file.filename.rsplit('.', 1)[1].lower()}")
    audio_filename = secure_filename(f"{job_id}_audio.{audio_file.filename.rsplit('.', 1)[1].lower()}")
    
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], image_filename)
    audio_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
    
    image_file.save(image_path)
    audio_file.save(audio_path)
    
    # Get parameters
    fps = int(request.form.get('fps', 30))
    duration = float(request.form.get('duration', 0)) if request.form.get('duration') else None
    
    # Create output path
    output_filename = f"{job_id}_output.mp4"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    # Initialize job
    jobs[job_id] = {
        'status': 'queued',
        'progress': 0,
        'created_at': datetime.now().isoformat(),
        'image_filename': image_file.filename,
        'audio_filename': audio_file.filename,
        'fps': fps,
        'duration': duration,
        'output_file': None,
        'error': None
    }
    
    # Start async video generation
    thread = threading.Thread(
        target=generate_video_async,
        args=(job_id, image_path, audio_path, output_path, fps, duration)
    )
    thread.start()
    
    return jsonify({'job_id': job_id})

@app.route('/status/<job_id>')
def get_status(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    return jsonify({
        'job_id': job_id,
        'status': jobs[job_id]['status'],
        'progress': jobs[job_id]['progress'],
        'error': jobs[job_id].get('error'),
        'created_at': jobs[job_id]['created_at']
    })

@app.route('/download/<job_id>')
def download_video(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    if jobs[job_id]['status'] != 'completed' or not jobs[job_id]['output_file']:
        return jsonify({'error': 'Video not ready'}), 400
    
    output_file = jobs[job_id]['output_file']
    if not os.path.exists(output_file):
        return jsonify({'error': 'Output file not found'}), 404
    
    return send_file(
        output_file,
        as_attachment=True,
        download_name=f"generated_video_{job_id[:8]}.mp4",
        mimetype='video/mp4'
    )

@app.route('/jobs')
def list_jobs():
    """List all jobs (for debugging/monitoring)"""
    return jsonify(jobs)

@app.route('/cleanup', methods=['POST'])
def cleanup_old_jobs():
    """Clean up old jobs and files (for maintenance)"""
    current_time = time.time()
    cleaned_jobs = []
    
    for job_id, job_info in list(jobs.items()):
        # Clean up jobs older than 24 hours
        job_time = datetime.fromisoformat(job_info['created_at']).timestamp()
        if current_time - job_time > 24 * 3600:  # 24 hours
            # Remove files
            try:
                if job_info.get('output_file') and os.path.exists(job_info['output_file']):
                    os.remove(job_info['output_file'])
                
                # Remove uploaded files
                image_pattern = f"{job_id}_image.*"
                audio_pattern = f"{job_id}_audio.*"
                
                for filename in os.listdir(app.config['UPLOAD_FOLDER']):
                    if filename.startswith(job_id):
                        os.remove(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                        
            except Exception as e:
                print(f"Error cleaning up job {job_id}: {e}")
            
            # Remove from jobs dict
            del jobs[job_id]
            cleaned_jobs.append(job_id)
    
    return jsonify({'cleaned_jobs': cleaned_jobs})

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large (max 100MB)'}), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Starting Video Generator Web Interface...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)
