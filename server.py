from flask import Flask, render_template, redirect, request, url_for, send_file, session, flash
from flask import jsonify, json
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import hashlib

# Interaction with the OS
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

# Used for DL applications, computer vision related processes
import torch
import torchvision

# For image preprocessing
from torchvision import transforms

# Combines dataset & sampler to provide iterable over the dataset
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset

import numpy as np
import cv2

# To recognise face from extracted frames
import face_recognition

# Autograd: PyTorch package for differentiation of all operations on Tensors
# Variable are wrappers around Tensors that allow easy automatic differentiation
from torch.autograd import Variable

import time

import sys
import re
import collections

# 'nn' Help us in creating & training of neural network
from torch import nn

# Contains definition for models for addressing different tasks i.e. image classification, object detection e.t.c.
from torchvision import models

from skimage import img_as_ubyte
import warnings
warnings.filterwarnings("ignore")

UPLOAD_FOLDER = 'Uploaded_Files'
video_path = ""

detectOutput = []

app = Flask("__main__", template_folder="templates")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'

# Simple user storage (in production, use a database)
# Format: {email: {'name': name, 'password': hashed_password, 'email': email}}
users_db = {}
pending_users = {}

# Email/SMS helpers
import smtplib
from email.mime.text import MIMEText

def send_email(subject, body, to_email):
    smtp_user = os.getenv('SMTP_USER', 'authencheck1@gmail.com')
    smtp_pass = os.getenv('SMTP_PASS')
    smtp_host = os.getenv('SMTP_HOST', 'smtp.gmail.com')
    smtp_port = int(os.getenv('SMTP_PORT', '587'))

    if not smtp_pass:
        print('SMTP_PASS not set; skipping email send. Would send to', to_email, 'with subject', subject)
        return False

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = smtp_user
    msg['To'] = to_email

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, [to_email], msg.as_string())
        return True
    except Exception as e:
        print('Email send failed:', e)
        return False

def send_sms(message, to_number):
    # Optional: Twilio if configured
    twilio_sid = os.getenv('TWILIO_ACCOUNT_SID')
    twilio_token = os.getenv('TWILIO_AUTH_TOKEN')
    twilio_from = os.getenv('TWILIO_FROM', '+19044931878')
    if not (twilio_sid and twilio_token and twilio_from):
        print('Twilio not configured; skipping SMS. Would send to', to_number, 'message:', message)
        return False
    try:
        from twilio.rest import Client
        client = Client(twilio_sid, twilio_token)
        client.messages.create(body=message, from_=twilio_from, to=to_number)
        return True
    except Exception as e:
        print('SMS send failed:', e)
        return False

# Creating Model Architecture

class Model(nn.Module):
  def __init__(self, num_classes, latent_dim= 2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
    super(Model, self).__init__()

    # returns a model pretrained on ImageNet dataset
    model = models.resnext50_32x4d(pretrained= True)

    # Sequential allows us to compose modules nn together
    self.model = nn.Sequential(*list(model.children())[:-2])

    # RNN to an input sequence
    self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)

    # Activation function
    self.relu = nn.LeakyReLU()

    # Dropping out units (hidden & visible) from NN, to avoid overfitting
    self.dp = nn.Dropout(0.4)

    # A module that creates single layer feed forward network with n inputs and m outputs
    self.linear1 = nn.Linear(2048, num_classes)

    # Applies 2D average adaptive pooling over an input signal composed of several input planes
    self.avgpool = nn.AdaptiveAvgPool2d(1)



  def forward(self, x):
    batch_size, seq_length, c, h, w = x.shape

    # new view of array with same data
    x = x.view(batch_size*seq_length, c, h, w)

    fmap = self.model(x)
    x = self.avgpool(fmap)
    x = x.view(batch_size, seq_length, 2048)
    x_lstm,_ = self.lstm(x, None)
    return fmap, self.dp(self.linear1(x_lstm[:,-1,:]))




im_size = 112

# std is used in conjunction with mean to summarize continuous data
mean = [0.485, 0.456, 0.406]

# provides the measure of dispersion of image grey level intensities
std = [0.229, 0.224, 0.225]

# Often used as the last layer of a nn to produce the final output
sm = nn.Softmax()

# Normalising our dataset using mean and std
inv_normalize = transforms.Normalize(mean=-1*np.divide(mean, std), std=np.divide([1,1,1], std))

# For image manipulation
def im_convert(tensor):
  image = tensor.to("cpu").clone().detach()
  image = image.squeeze()
  image = inv_normalize(image)
  image = image.numpy()
  image = image.transpose(1,2,0)
  image = image.clip(0,1)
  cv2.imwrite('./2.png', image*255)
  return image

# For prediction of output (optimized for speed)
def predict(model, img, path='./'):
  # Disable gradient computation for faster inference
  with torch.no_grad():
    # use this command for gpu    
    # fmap, logits = model(img.to('cuda'))
    fmap, logits = model(img)
    # Removed unnecessary operations (params, weight_softmax) for speed
    logits = sm(logits)
    _, prediction = torch.max(logits, 1)
    confidence = logits[:, int(prediction.item())].item()*100
    print('confidence of prediction: ', confidence)
    return [int(prediction.item()), confidence]

# Load model once at startup for faster processing
print("Loading deepfake detection model...")
_model = None
_model_path = 'model/df_model.pt'
def load_model():
    global _model
    if _model is None:
        _model = Model(2)
        if os.path.exists(_model_path):
            _model.load_state_dict(torch.load(_model_path, map_location=torch.device('cpu')))
            _model.eval()
            print("Model loaded successfully!")
        else:
            print(f"Warning: Model file not found at {_model_path}")
    return _model

# Use faster face detector (OpenCV DNN is faster than face_recognition)
face_detector = None
def init_face_detector():
    global face_detector
    try:
        # Try to use OpenCV DNN face detector (much faster)
        prototxt_path = None
        model_path = None
        # Check for common paths
        if os.path.exists('opencv_face_detector.pbtxt'):
            prototxt_path = 'opencv_face_detector.pbtxt'
            model_path = 'opencv_face_detector_uint8.pb'
        if prototxt_path and os.path.exists(model_path):
            face_detector = cv2.dnn.readNetFromTensorflow(model_path, prototxt_path)
            print("Using OpenCV DNN face detector")
        else:
            # Fallback to Haar Cascade (faster than face_recognition)
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                face_detector = cv2.CascadeClassifier(cascade_path)
                print("Using Haar Cascade face detector")
            else:
                print("Using face_recognition (slower)")
                face_detector = None
    except Exception as e:
        print(f"Face detector initialization error: {e}, using face_recognition")
        face_detector = None

# Initialize face detector at startup
init_face_detector()


# To validate the dataset
class validation_dataset(Dataset):
  def __init__(self, video_names, sequence_length = 60, transform=None):
    self.video_names = video_names
    self.transform = transform
    self.count = sequence_length

  # To get number of videos
  def __len__(self):
    return len(self.video_names)

  # To get number of frames (optimized with faster face detection)
  def __getitem__(self, idx):
    video_path = self.video_names[idx]
    frames = []
    
    # Use faster face detection methods
    def detect_face_fast(frame):
      global face_detector
      h, w = frame.shape[:2]
      
      # Try OpenCV DNN face detector first (fastest)
      if face_detector is not None and hasattr(face_detector, 'forward'):
        try:
          blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123])
          face_detector.setInput(blob)
          detections = face_detector.forward()
          for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
              box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
              left, top, right, bottom = box.astype("int")
              return top, right, bottom, left
        except:
          pass
      
      # Try Haar Cascade (faster than face_recognition) - use smaller resolution for speed
      if face_detector is not None and hasattr(face_detector, 'detectMultiScale'):
        try:
          # Resize frame for faster face detection (reduce by 50% for speed)
          small_frame = cv2.resize(frame, (frame.shape[1]//2, frame.shape[0]//2))
          gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
          faces = face_detector.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
          if len(faces) > 0:
            x, y, w, h = faces[0]
            # Scale back to original frame size
            x, y, w, h = x*2, y*2, w*2, h*2
            return y, x+w, y+h, x
        except:
          pass
      
      # Fallback to face_recognition (slower but more accurate)
      try:
        faces = face_recognition.face_locations(frame)
        if len(faces) > 0:
          top, right, bottom, left = faces[0]
          return top, right, bottom, left
      except:
        pass
      
      return None
    
    # Extract and process frames with optimized face detection
    last_face_coords = None  # Cache face location for speed
    for i, frame in enumerate(self.frame_extract(video_path)):
      # Only detect face every 2-3 frames to save time, reuse previous location
      if i % 2 == 0 or last_face_coords is None:
        face_coords = detect_face_fast(frame)
        if face_coords:
          last_face_coords = face_coords
        elif last_face_coords:
          # Reuse last known face location if detection fails
          face_coords = last_face_coords
        else:
          face_coords = None
      else:
        # Reuse cached face location
        face_coords = last_face_coords
      
      if face_coords:
        top, right, bottom, left = face_coords
        # Ensure coordinates are valid
        top = max(0, top)
        left = max(0, left)
        bottom = min(frame.shape[0], bottom)
        right = min(frame.shape[1], right)
        if bottom > top and right > left:
          frame = frame[top:bottom, left:right, :]
      
      # Skip empty frames
      if frame.size == 0:
        continue
      
      frames.append(self.transform(frame))
      if(len(frames) == self.count):
        break
    
    # If we don't have enough frames, pad with last frame
    while len(frames) < self.count and len(frames) > 0:
      frames.append(frames[-1])
    
    if len(frames) == 0:
      # Return a default frame if no frames extracted
      default_frame = np.zeros((112, 112, 3), dtype=np.uint8)
      frames = [self.transform(default_frame)] * self.count
    
    frames = torch.stack(frames)
    frames = frames[:self.count]
    return frames.unsqueeze(0)

  # To extract number of frames (optimized - aggressive frame skipping for speed)
  def frame_extract(self, path):
    vidObj = cv2.VideoCapture(path)
    fps = vidObj.get(cv2.CAP_PROP_FPS)
    total_frames = int(vidObj.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # More aggressive frame skipping for faster processing
    # Calculate optimal skip interval based on video length and needed frames
    if total_frames > 200:
      # For very long videos, skip more aggressively
      skip_frames = max(2, total_frames // (self.count * 4))
    elif total_frames > 100:
      skip_frames = max(1, total_frames // (self.count * 3))
    else:
      skip_frames = 1
    
    # Jump directly to frames we need (faster than sequential reading)
    frames_to_extract = []
    target_frames = min(self.count * 2, total_frames)  # Extract extra frames for face detection failures
    
    # Calculate which frames to extract
    for i in range(0, total_frames, skip_frames):
      if len(frames_to_extract) >= target_frames:
        break
      frames_to_extract.append(i)
    
    # Extract frames efficiently
    for frame_num in frames_to_extract:
      vidObj.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
      success, image = vidObj.read()
      if success:
        yield image
      else:
        break
    
    vidObj.release()


def detectFakeVideo(videoPath):
    im_size = 112
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transforms = transforms.Compose([
                                        transforms.ToPILImage(),
                                        transforms.Resize((im_size,im_size)),
                                        transforms.ToTensor(),
                                        transforms.Normalize(mean,std)])
    path_to_videos= [videoPath]

    # Further reduced sequence_length from 10 to 8 for even faster processing (still maintains good accuracy)
    video_dataset = validation_dataset(path_to_videos, sequence_length=8, transform=train_transforms)
    
    # Use pre-loaded model instead of loading every time (major speed improvement)
    model = load_model()
    
    # use this command for gpu
    # model = model.cuda()
    for i in range(0,len(path_to_videos)):
        print(path_to_videos[i])
        prediction = predict(model,video_dataset[i],'./')
        if prediction[0] == 1:
            print("REAL")
        else:
            print("FAKE")
    return prediction


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        login_identifier = request.form.get('login_identifier', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember')
        
        # Try to find user by email or phone
        user_key = None
        # Check if it's an email (contains @)
        if '@' in login_identifier:
            email = login_identifier.lower().strip()
            if email in users_db:
                user_key = email
        else:
            # It's a phone number, search for it
            for key, user in users_db.items():
                if user.get('phone') == login_identifier:
                    user_key = key
                    break
        
        if user_key and user_key in users_db:
            user = users_db[user_key]
            if check_password_hash(user['password'], password):
                session['user_id'] = hashlib.md5(user_key.encode()).hexdigest()
                session['user_name'] = user['name']
                session['user_email'] = user.get('email', '')
                if remember:
                    session.permanent = True
                flash('Login successful!', 'success')
                # Redirect to detection page if they were trying to access it, otherwise homepage
                next_page = request.args.get('next', 'homepage')
                if next_page == 'detect':
                    return redirect(url_for('detect_page'))
                return redirect(url_for('homepage'))
            else:
                return render_template('login.html', error='Invalid email/phone or password')
        else:
            return render_template('login.html', error='Invalid email/phone or password')
    
    # If already logged in, redirect to home
    if session.get('user_id'):
        return redirect(url_for('homepage'))
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').lower().strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        terms = request.form.get('terms')
        
        # Validation
        if not name or not password:
            return render_template('signup.html', error='Name and password are required')
        
        if not email:
            return render_template('signup.html', error='Email address is required')
        
        # Check if email already exists
        if email in users_db:
            return render_template('signup.html', error='Email already registered')
        
        if len(password) < 8:
            return render_template('signup.html', error='Password must be at least 8 characters long')
        
        if password != confirm_password:
            return render_template('signup.html', error='Passwords do not match')
        
        if not terms:
            return render_template('signup.html', error='You must agree to the Terms of Service')
        
        # Create user account directly (no OTP verification)
        users_db[email] = {
            'name': name,
            'email': email,
            'password': generate_password_hash(password)
        }
        
        # Log in the user automatically
        session['user_id'] = hashlib.md5(email.encode()).hexdigest()
        session['user_name'] = name
        session['user_email'] = email
        
        flash('Account created successfully!', 'success')
        return redirect(url_for('detect_page'))
    
    # If already logged in, redirect to home
    if session.get('user_id'):
        return redirect(url_for('homepage'))
    
    return render_template('signup.html')

@app.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    identifier = session.get('pending_identifier')
    verification_method = session.get('verification_method', 'email')
    
    if not identifier or identifier not in pending_users:
        return redirect(url_for('signup'))

    if request.method == 'POST':
        code = request.form.get('otp', '').strip()
        record = pending_users.get(identifier)
        import time
        if record and record['otp'] == code and time.time() < record['otp_expires']:
            # Activate user - use email as key if available, otherwise use phone
            user_key = record['email'] if record['email'] else record['phone']
            users_db[user_key] = {
                'name': record['name'],
                'email': record['email'],
                'phone': record['phone'],
                'password': record['password_hash']
            }
            # Clear pending and login
            pending_users.pop(identifier, None)
            session.pop('pending_email', None)
            session.pop('pending_phone', None)
            session.pop('pending_identifier', None)
            session.pop('verification_method', None)
            session['user_id'] = hashlib.md5(user_key.encode()).hexdigest()
            session['user_name'] = users_db[user_key]['name']
            session['user_email'] = record['email'] if record['email'] else ''
            flash('Verification successful! Account created.', 'success')
            return redirect(url_for('homepage'))
        else:
            pending_email = record['email'] if record else ''
            pending_phone = record['phone'] if record else ''
            return render_template('verify-otp.html', error='Invalid or expired OTP',
                                   pending_email=pending_email, pending_phone=pending_phone,
                                   verification_method=verification_method)

    record = pending_users.get(identifier, {})
    pending_email = record.get('email', '')
    pending_phone = record.get('phone', '')
    return render_template('verify-otp.html', pending_email=pending_email, 
                         pending_phone=pending_phone, verification_method=verification_method)

@app.route('/resend-otp', methods=['POST'])
def resend_otp():
    identifier = session.get('pending_identifier')
    verification_method = session.get('verification_method', 'email')
    
    if not identifier or identifier not in pending_users:
        return redirect(url_for('signup'))
    
    import random, time
    otp = f"{random.randint(100000, 999999)}"
    pending_users[identifier]['otp'] = otp
    pending_users[identifier]['otp_expires'] = time.time() + 10 * 60
    
    record = pending_users[identifier]
    otp_sent = False
    
    if verification_method == 'email':
        email = record.get('email', '')
        if email:
            otp_sent = send_email('Your AuthenCheck OTP', f'Your verification code is: {otp}', email)
            if not otp_sent:
                print(f'[DEV MODE] Resend OTP for {email}: {otp}')
                flash(f'New OTP sent to {email}. If you don\'t receive it, check console logs.', 'success')
            else:
                flash(f'New OTP sent to {email}.', 'success')
    else:  # phone
        phone = record.get('phone', '')
        if phone:
            otp_sent = send_sms(f'AuthenCheck OTP: {otp}', phone)
            if not otp_sent:
                print(f'[DEV MODE] Resend OTP for {phone}: {otp}')
                flash(f'New OTP sent to {phone}. If you don\'t receive it, check console logs.', 'success')
            else:
                flash(f'New OTP sent to {phone}.', 'success')
    
    return redirect(url_for('verify_otp'))

@app.route('/logout', methods=['GET'])
def logout():
    session.clear()
    flash('You have been logged out successfully', 'success')
    return redirect(url_for('login'))

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').lower().strip()
        
        if email in users_db:
            # In production, send actual email with reset link
            # For demo, just show success message
            return render_template('forgot-password.html', 
                                 success='If an account exists with this email, we have sent password reset instructions.')
        else:
            # Don't reveal if email exists (security best practice)
            return render_template('forgot-password.html', 
                                 success='If an account exists with this email, we have sent password reset instructions.')
    
    return render_template('forgot-password.html')

@app.route('/', methods=['POST', 'GET'])
def homepage():
  return render_template('home.html')

@app.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/about', methods=['GET'])
def about():
    return render_template('about.html')

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        # Handle contact form submission
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        # Send email to authencheck inbox if SMTP configured
        subject = f"New Contact from {name}"
        body = f"From: {name} <{email}>\n\n{message}"
        send_email(subject, body, os.getenv('CONTACT_TO', 'authencheck1@gmail.com'))
        flash('Message sent! We will reply from authencheck1@gmail.com.', 'success')
        return render_template('contact.html', success=True)
    return render_template('contact.html')

@app.route('/pricing', methods=['GET'])
def pricing():
    return render_template('pricing.html')

@app.route('/demos', methods=['GET'])
def demos():
    return render_template('demos.html')

@app.route('/detect', methods=['GET'])
def detect_page():
    # Check if user is logged in
    if not session.get('user_id'):
        flash('Please login or signup to access the detection section.', 'error')
        return redirect(url_for('login', next='detect'))
    return render_template('detect.html')


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    # Require login for analysis (same behavior as detect page)
    if not session.get('user_id'):
        flash('Please login or signup to access the detection section.', 'error')
        return jsonify({'error': 'authentication_required'}), 401

    # Accept either form data or JSON
    text = ''
    if request.is_json:
        payload = request.get_json()
        text = payload.get('text', '') if payload else ''
    else:
        text = request.form.get('text', '')

    text = (text or '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    # Simple heuristic text analysis to detect likely machine-generated text
    tokens = re.findall(r"\w+", text.lower())
    total = len(tokens)
    unique = len(set(tokens))
    lexical_diversity = (unique / total) if total > 0 else 0.0

    freqs = collections.Counter(tokens)
    max_freq = freqs.most_common(1)[0][1] if freqs else 0
    repetition = (max_freq / total) if total > 0 else 0.0

    punctuation_count = len(re.findall(r"[^\w\s]", text))
    punct_ratio = (punctuation_count / len(text)) if len(text) > 0 else 0.0

    # Compose a simple score: higher lexical diversity and lower repetition -> more human-like
    score = lexical_diversity * 0.6 + (1 - repetition) * 0.3 + (1 - punct_ratio) * 0.1
    confidence = max(0.0, min(100.0, score * 100.0))

    # Heuristic thresholding for classification
    # These are conservative defaults for demo purposes
    if lexical_diversity < 0.5 or repetition > 0.35:
        output = 'FAKE'
    else:
        output = 'REAL'

    result = {'output': output, 'confidence': round(confidence, 2),
              'lexical_diversity': round(lexical_diversity, 3),
              'repetition': round(repetition, 3), 'punct_ratio': round(punct_ratio, 3)}

    return jsonify(result)

@app.route('/Detect', methods=['POST', 'GET'])
def DetectPage():
    # Check if user is logged in
    if not session.get('user_id'):
        flash('Please login or signup to access the detection section.', 'error')
        return redirect(url_for('login', next='detect'))
    
    if request.method == 'GET':
        return render_template('detect.html')
    if request.method == 'POST':
        video = request.files['video']
        print(video.filename)
        video_filename = secure_filename(video.filename)
        video.save(os.path.join(app.config['UPLOAD_FOLDER'], video_filename))
        video_path = "Uploaded_Files/" + video_filename
        prediction = detectFakeVideo(video_path)
        print(prediction)
        if prediction[0] == 0:
              output = "FAKE"
        else:
              output = "REAL"
        confidence = prediction[1]
        data = {'output': output, 'confidence': float(confidence)}
        os.remove(video_path);
        return render_template('detect.html', data=json.dumps(data))


if __name__ == '__main__':
    print("=" * 50)
    print("Starting DeepFake Detection Server")
    print("=" * 50)
    # Preload model for faster detection
    try:
        load_model()
        print("Model ready for detection!")
    except Exception as e:
        print(f"Warning: Could not preload model: {e}")
        print("Model will be loaded on first detection request")
    print("Server running on: http://localhost:3000")
    print("Open your browser and navigate to the URL above")
    print("=" * 50)
    app.run(host='0.0.0.0', port=3000, debug=True)