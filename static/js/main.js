// Dark Mode Functionality
function initDarkMode() {
    const themeToggle = document.getElementById('theme-toggle');
    const body = document.body;
    
    // Check localStorage for saved theme preference
    const savedTheme = localStorage.getItem('theme') || 'light';
    if (savedTheme === 'dark') {
        body.classList.add('dark-mode');
        body.classList.remove('light-mode');
        themeToggle.textContent = '☀️';
    } else {
        body.classList.add('light-mode');
        body.classList.remove('dark-mode');
        themeToggle.textContent = '🌙';
    }
    
    // Toggle theme on button click
    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            if (body.classList.contains('dark-mode')) {
                body.classList.remove('dark-mode');
                body.classList.add('light-mode');
                themeToggle.textContent = '🌙';
                localStorage.setItem('theme', 'light');
            } else {
                body.classList.remove('light-mode');
                body.classList.add('dark-mode');
                themeToggle.textContent = '☀️';
                localStorage.setItem('theme', 'dark');
            }
        });
    }
}

// Navigation functionality
document.addEventListener('DOMContentLoaded', function() {
    // Initialize dark mode
    initDarkMode();
    
    // Set active nav link based on current page
    const currentPath = window.location.pathname;
    const navLinks = document.querySelectorAll('.nav-links a');
    
    navLinks.forEach(link => {
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
    
    // File upload functionality
    const uploadArea = document.querySelector('.upload-area');
    const fileInput = document.querySelector('.file-input');
    const submitBtn = document.getElementById('submit-btn');
    const modeVideoBtn = document.getElementById('mode-video');
    const modeTextBtn = document.getElementById('mode-text');
    const modeExtensionBtn = document.getElementById('mode-extension');
    const textSection = document.getElementById('text-analysis-section');
    const extensionSection = document.getElementById('extension-section');
    const textInput = document.getElementById('text-input');
    const analyzeTextBtn = document.getElementById('analyze-text-btn');
    
    if (uploadArea && fileInput) {
        // Click to upload
        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });
        
        // Drag and drop
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('drag-over');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('drag-over');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('drag-over');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                fileInput.files = files;
                handleFileSelect(files[0]);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });
    }
    
    // Mode buttons: switch between video, text, extension
    if (modeVideoBtn) {
        modeVideoBtn.addEventListener('click', () => {
            if (textSection) textSection.style.display = 'none';
            if (extensionSection) extensionSection.style.display = 'none';
            if (uploadArea) uploadArea.style.display = 'block';
            if (submitBtn) submitBtn.style.display = fileInput && fileInput.files.length ? 'inline-block' : 'none';
        });
    }
    if (modeTextBtn) {
        modeTextBtn.addEventListener('click', () => {
            if (uploadArea) uploadArea.style.display = 'none';
            if (extensionSection) extensionSection.style.display = 'none';
            if (textSection) textSection.style.display = 'block';
        });
    }
    if (modeExtensionBtn) {
        modeExtensionBtn.addEventListener('click', () => {
            if (uploadArea) uploadArea.style.display = 'none';
            if (textSection) textSection.style.display = 'none';
            if (extensionSection) extensionSection.style.display = 'block';
        });
    }

    // Text analysis button
    if (analyzeTextBtn && textInput) {
        analyzeTextBtn.addEventListener('click', async () => {
            const text = textInput.value.trim();
            if (!text || text.length < 20) {
                alert('Please paste at least a short paragraph (20+ characters) for analysis.');
                return;
            }
            const loading = document.querySelector('.loading');
            const resultsSection = document.querySelector('.results-section');
            if (loading) loading.classList.add('show');
            if (resultsSection) resultsSection.classList.remove('show');

            try {
                const res = await fetch('/analyze_text', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text })
                });
                if (!res.ok) {
                    const err = await res.json().catch(() => ({}));
                    alert('Analysis failed: ' + (err.error || res.statusText));
                    if (loading) loading.classList.remove('show');
                    return;
                }
                const data = await res.json();
                if (data && data.output && data.confidence !== undefined) {
                    displayResults({ output: data.output, confidence: data.confidence });
                } else {
                    alert('Unexpected response from server');
                }
            } catch (e) {
                console.error(e);
                alert('Failed to analyze text.');
            } finally {
                if (loading) loading.classList.remove('show');
            }
        });
    }
    
    // Handle file selection
    function handleFileSelect(file) {
        if (file.type.startsWith('video/')) {
            const fileName = document.getElementById('file-name');
            if (fileName) {
                fileName.textContent = file.name;
                fileName.style.display = 'block';
            }
            if (submitBtn) {
                submitBtn.style.display = 'inline-block';
            }
        } else {
            alert('Please select a video file (MP4, MOV, etc.)');
        }
    }
    
    // Form submission
    const uploadForm = document.getElementById('upload-form');
    if (uploadForm) {
        uploadForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const loading = document.querySelector('.loading');
            const resultsSection = document.querySelector('.results-section');
            
            if (loading) loading.classList.add('show');
            if (resultsSection) resultsSection.classList.remove('show');
            
            const formData = new FormData(uploadForm);
            
            try {
                const response = await fetch('/Detect', {
                    method: 'POST',
                    body: formData
                });
                
                const html = await response.text();
                const parser = new DOMParser();
                const doc = parser.parseFromString(html, 'text/html');
                
                // Extract data from script tag
                const scriptTag = doc.querySelector('script[type="text/JavaScript"]');
                if (scriptTag) {
                    const scriptContent = scriptTag.textContent;
                    console.log('Script content:', scriptContent);
                    
                    // Try to extract JSON data - handle both quoted and unquoted JSON
                    let data = null;
                    
                    // Method 1: If it's already a JSON object in the script
                    const jsonMatch = scriptContent.match(/window\.data\s*=\s*({.+?});/s);
                    if (jsonMatch && jsonMatch[1]) {
                        try {
                            data = JSON.parse(jsonMatch[1]);
                        } catch (e) {
                            console.error('Error parsing JSON object:', e);
                        }
                    }
                    
                    // Method 2: If it's a quoted JSON string
                    if (!data) {
                        const stringMatch = scriptContent.match(/window\.data\s*=\s*"(.+?)";/);
                        if (stringMatch && stringMatch[1]) {
                            try {
                                const decoded = stringMatch[1].replace(/&#34;/g, '"').replace(/&quot;/g, '"');
                                data = JSON.parse(decoded);
                            } catch (e) {
                                console.error('Error parsing JSON string:', e);
                            }
                        }
                    }
                    
                    if (data && data.output && data.confidence !== undefined) {
                        console.log('Displaying results from form submission:', data);
                        displayResults(data);
                    } else {
                        console.error('No valid data found in response');
                    }
                } else {
                    console.error('No script tag found in response');
                }
                
                if (loading) loading.classList.remove('show');
            } catch (error) {
                console.error('Error:', error);
                alert('An error occurred. Please try again.');
                if (loading) loading.classList.remove('show');
            }
        });
    }
    
    // Display results
    function displayResults(data) {
        const resultsSection = document.querySelector('.results-section');
        const resultOutput = document.getElementById('result-output');
        const confidenceValue = document.getElementById('confidence-value');
        const scoreCircle = document.querySelector('.score-circle');
        const scoreValue = document.querySelector('.score-value');
        const resultTitle = document.querySelector('.result-title h2');
        const resultSubtitle = document.querySelector('.result-title p');
        const confidenceDisplay = document.querySelector('.confidence-display');
        
        if (resultsSection) {
            resultsSection.classList.add('show');
            // Add extra margin to prevent footer overlap
            resultsSection.style.marginBottom = '15vh';
            resultsSection.style.paddingBottom = '2rem';
            setTimeout(() => {
                resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 100);
        }
        
        if (resultOutput) {
            resultOutput.textContent = data.output || 'N/A';
            resultOutput.style.color = data.output === 'REAL' ? '#4ecca3' : '#ff6b6b';
        }
        
        const confidence = data.confidence || 0;
        if (confidenceValue) {
            confidenceValue.textContent = confidence.toFixed(2) + '%';
        }
        
        if (scoreValue) {
            scoreValue.textContent = Math.round(confidence) + '%';
        }
        
        if (scoreCircle) {
            const percentage = (confidence / 100) * 360;
            scoreCircle.style.background = `conic-gradient(#4ecca3 0deg ${percentage}deg, #E0F2F7 ${percentage}deg 360deg)`;
        }
        
        if (resultTitle) {
            resultTitle.textContent = data.output === 'REAL' ? 'Likely Authentic' : 'Likely Fake';
        }
        
        if (resultSubtitle) {
            resultSubtitle.textContent = data.output === 'REAL' 
                ? 'This content shows minimal signs of AI manipulation' 
                : 'This content shows signs of potential AI manipulation';
        }
        
        // Position confidence display properly to avoid footer overlap
        if (confidenceDisplay) {
            confidenceDisplay.style.marginTop = '2rem';
            confidenceDisplay.style.marginBottom = '3rem';
            confidenceDisplay.style.position = 'relative';
            confidenceDisplay.style.zIndex = '1';
        }
    }
    
    // Check for existing results on page load (for server-rendered results)
    if (typeof window.data !== 'undefined' && window.data) {
        try {
            let data;
            // If it's already an object, use it directly
            if (typeof window.data === 'object') {
                data = window.data;
            } 
            // If it's a string, parse it
            else if (typeof window.data === 'string') {
                data = JSON.parse(window.data);
            }
            
            if (data && data.output && (data.confidence !== undefined)) {
                console.log('Displaying results:', data);
                setTimeout(() => displayResults(data), 200);
            }
        } catch (e) {
            console.error('Error parsing window.data:', e, window.data);
        }
    }
    
    // Contact form submission (form will submit normally via POST, no need to prevent default)
    
    // Auto-hide flash messages after 5 seconds
    const flashMessages = document.querySelectorAll('[style*="position: fixed"] div');
    flashMessages.forEach(msg => {
        setTimeout(() => {
            msg.style.transition = 'opacity 0.5s';
            msg.style.opacity = '0';
            setTimeout(() => msg.remove(), 500);
        }, 5000);
    });
    
    // Password validation for signup
    const signupForm = document.getElementById('signup-form');
    if (signupForm) {
        const password = document.getElementById('password');
        const confirmPassword = document.getElementById('confirm_password');
        
        function validatePasswords() {
            if (password.value !== confirmPassword.value) {
                confirmPassword.setCustomValidity('Passwords do not match');
            } else {
                confirmPassword.setCustomValidity('');
            }
        }
        
        if (password) password.addEventListener('input', validatePasswords);
        if (confirmPassword) confirmPassword.addEventListener('input', validatePasswords);
    }
});

