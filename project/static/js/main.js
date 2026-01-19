/**
 * Medical Image Classifier - Main JavaScript
 * Handles UI interactions, animations, and API calls
 */

// Global variables
let currentUpload = null;
let analysisInProgress = false;

// Initialize application when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

/**
 * Initialize the application
 */
function initializeApp() {
    // Initialize tooltips
    initializeTooltips();
    
    // Initialize animations
    initializeAnimations();
    
    // Initialize API health check
    checkAPIHealth();
    
    // Initialize file upload handlers
    initializeFileUpload();
    
    // Initialize result handlers
    initializeResultHandlers();
    
    console.log('Medical Image Classifier initialized');
}

/**
 * Initialize Bootstrap tooltips
 */
function initializeTooltips() {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function(tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

/**
 * Initialize scroll animations
 */
function initializeAnimations() {
    // Intersection Observer for fade-in animations
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };
    
    const observer = new IntersectionObserver(function(entries) {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in');
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
            }
        });
    }, observerOptions);
    
    // Observe elements with animation classes
    document.querySelectorAll('.animate-on-scroll').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(20px)';
        el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
        observer.observe(el);
    });
}

/**
 * Check API health status
 */
async function checkAPIHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        if (data.status === 'healthy') {
            showNotification('System ready', 'success', 2000);
        } else {
            showNotification('System warning: Check model status', 'warning');
        }
    } catch (error) {
        console.error('Health check failed:', error);
        showNotification('System error: API unavailable', 'danger');
    }
}

/**
 * Initialize file upload functionality
 */
function initializeFileUpload() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    
    if (!uploadArea || !fileInput) return;
    
    // Drag and drop handlers
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    
    // File input change handler
    fileInput.addEventListener('change', handleFileSelect);
    
    // Click to upload
    uploadArea.addEventListener('click', () => {
        if (!analysisInProgress) {
            fileInput.click();
        }
    });
}

/**
 * Handle drag over event
 */
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.add('drag-over');
}

/**
 * Handle drag leave event
 */
function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.remove('drag-over');
}

/**
 * Handle file drop event
 */
function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.remove('drag-over');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelection(files[0]);
    }
}

/**
 * Handle file input selection
 */
function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
    }
}

/**
 * Handle file selection and validation
 */
function handleFileSelection(file) {
    // Validate file type
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp', 'image/tiff'];
    if (!allowedTypes.includes(file.type)) {
        showNotification('Please select a valid image file (JPG, PNG, BMP, TIFF)', 'danger');
        return;
    }
    
    // Validate file size (16MB max)
    const maxSize = 16 * 1024 * 1024;
    if (file.size > maxSize) {
        showNotification('File size must be less than 16MB', 'danger');
        return;
    }
    
    // Store current upload
    currentUpload = file;
    
    // Show file preview
    showFilePreview(file);
    
    // Enable analyze button
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (analyzeBtn) {
        analyzeBtn.disabled = false;
    }
}

/**
 * Show file preview
 */
function showFilePreview(file) {
    const previewContainer = document.getElementById('filePreview');
    const previewImage = document.getElementById('previewImage');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    
    if (!previewContainer) return;
    
    // Create file reader
    const reader = new FileReader();
    reader.onload = function(e) {
        if (previewImage) previewImage.src = e.target.result;
        if (fileName) fileName.textContent = file.name;
        if (fileSize) fileSize.textContent = formatFileSize(file.size);
        
        // Show preview with animation
        previewContainer.style.display = 'block';
        setTimeout(() => {
            previewContainer.style.opacity = '1';
        }, 10);
    };
    reader.readAsDataURL(file);
}

/**
 * Clear file selection
 */
function clearFile() {
    currentUpload = null;
    
    const fileInput = document.getElementById('fileInput');
    const previewContainer = document.getElementById('filePreview');
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    if (fileInput) fileInput.value = '';
    if (previewContainer) previewContainer.style.display = 'none';
    if (analyzeBtn) analyzeBtn.disabled = true;
}

/**
 * Analyze uploaded image
 */
async function analyzeImage() {
    if (!currentUpload || analysisInProgress) return;
    
    analysisInProgress = true;
    
    // Show loading state
    showLoadingState();
    
    try {
        // Create form data
        const formData = new FormData();
        formData.append('file', currentUpload);
        
        // Start progress animation
        animateProgress();
        
        // Make API request
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        
        if (result.success) {
            // Show results
            showAnalysisResults(result);
        } else {
            throw new Error(result.error || 'Analysis failed');
        }
        
    } catch (error) {
        console.error('Analysis error:', error);
        showNotification(`Analysis failed: ${error.message}`, 'danger');
        hideLoadingState();
    } finally {
        analysisInProgress = false;
    }
}

/**
 * Show loading state
 */
function showLoadingState() {
    const loadingSection = document.getElementById('loadingSection');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = document.getElementById('btnText');
    
    if (loadingSection) loadingSection.style.display = 'block';
    if (analyzeBtn) analyzeBtn.disabled = true;
    if (btnText) btnText.textContent = 'Analyzing...';
}

/**
 * Hide loading state
 */
function hideLoadingState() {
    const loadingSection = document.getElementById('loadingSection');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const btnText = document.getElementById('btnText');
    
    if (loadingSection) loadingSection.style.display = 'none';
    if (analyzeBtn) analyzeBtn.disabled = false;
    if (btnText) btnText.textContent = 'Analyze Image';
}

/**
 * Animate progress bar
 */
function animateProgress() {
    const progressBar = document.getElementById('analysisProgress');
    if (!progressBar) return;
    
    let progress = 0;
    const interval = setInterval(() => {
        progress += Math.random() * 15;
        if (progress > 90) progress = 90;
        progressBar.style.width = progress + '%';
        
        if (!analysisInProgress) {
            clearInterval(interval);
            progressBar.style.width = '100%';
        }
    }, 200);
}

/**
 * Show analysis results
 */
function showAnalysisResults(result) {
    // Create results HTML
    const resultsHTML = createResultsHTML(result);
    
    // Replace page content or redirect
    if (typeof result.redirect_url !== 'undefined') {
        window.location.href = result.redirect_url;
    } else {
        // Update page content
        document.body.innerHTML = resultsHTML;
    }
}

/**
 * Create results HTML
 */
function createResultsHTML(result) {
    const prediction = result.prediction;
    const confidence = prediction.confidence_percentage;
    
    return `
        <div class="container py-5">
            <div class="row justify-content-center">
                <div class="col-lg-8">
                    <div class="text-center mb-5">
                        <h1 class="display-5 fw-bold text-success">
                            <i class="fas fa-check-circle me-3"></i>
                            Analysis Complete
                        </h1>
                    </div>
                    
                    <div class="card shadow-lg">
                        <div class="card-body p-5">
                            <div class="row">
                                <div class="col-md-6">
                                    <h5>Prediction Result</h5>
                                    <h3 class="text-primary">${prediction.predicted_class}</h3>
                                    <div class="progress mb-3" style="height: 10px;">
                                        <div class="progress-bar ${confidence >= 80 ? 'bg-success' : confidence >= 60 ? 'bg-warning' : 'bg-danger'}" 
                                             style="width: ${confidence}%"></div>
                                    </div>
                                    <p>Confidence: ${confidence.toFixed(1)}%</p>
                                </div>
                                <div class="col-md-6">
                                    <h5>All Probabilities</h5>
                                    ${Object.entries(prediction.class_probabilities).map(([className, prob]) => `
                                        <div class="d-flex justify-content-between mb-1">
                                            <span>${className}</span>
                                            <span>${(prob * 100).toFixed(1)}%</span>
                                        </div>
                                    `).join('')}
                                </div>
                            </div>
                            
                            <div class="text-center mt-4">
                                <button class="btn btn-primary" onclick="location.reload()">
                                    Analyze Another Image
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;
}

/**
 * Initialize result handlers
 */
function initializeResultHandlers() {
    // Download result handler
    window.downloadResult = function(resultId) {
        // Implementation for downloading results
        console.log('Downloading result:', resultId);
    };
    
    // View result details handler
    window.viewResultDetails = function(resultId) {
        // Implementation for viewing result details
        console.log('Viewing result details:', resultId);
    };
}

/**
 * Show notification
 */
function showNotification(message, type = 'info', duration = 5000) {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `alert alert-${type} alert-dismissible fade show notification`;
    notification.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    // Add to page
    const container = document.querySelector('.container') || document.body;
    container.insertBefore(notification, container.firstChild);
    
    // Auto dismiss
    if (duration > 0) {
        setTimeout(() => {
            if (notification.parentNode) {
                notification.remove();
            }
        }, duration);
    }
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * Debounce function
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

/**
 * Throttle function
 */
function throttle(func, limit) {
    let inThrottle;
    return function() {
        const args = arguments;
        const context = this;
        if (!inThrottle) {
            func.apply(context, args);
            inThrottle = true;
            setTimeout(() => inThrottle = false, limit);
        }
    };
}

/**
 * Get model information
 */
async function getModelInfo() {
    try {
        const response = await fetch('/api/model-info');
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Failed to get model info:', error);
        return null;
    }
}

/**
 * Export results to JSON
 */
function exportResults(results, filename = 'medical_analysis_results.json') {
    const dataStr = JSON.stringify(results, null, 2);
    const dataBlob = new Blob([dataStr], {type: 'application/json'});
    
    const link = document.createElement('a');
    link.href = URL.createObjectURL(dataBlob);
    link.download = filename;
    link.click();
}

/**
 * Copy text to clipboard
 */
async function copyToClipboard(text) {
    try {
        await navigator.clipboard.writeText(text);
        showNotification('Copied to clipboard', 'success', 2000);
    } catch (error) {
        console.error('Failed to copy to clipboard:', error);
        showNotification('Failed to copy to clipboard', 'danger');
    }
}

/**
 * Validate image file
 */
function validateImageFile(file) {
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp', 'image/tiff'];
    const maxSize = 16 * 1024 * 1024; // 16MB
    
    if (!allowedTypes.includes(file.type)) {
        return { valid: false, error: 'Invalid file type. Please select JPG, PNG, BMP, or TIFF.' };
    }
    
    if (file.size > maxSize) {
        return { valid: false, error: 'File too large. Maximum size is 16MB.' };
    }
    
    return { valid: true };
}

/**
 * Handle keyboard shortcuts
 */
document.addEventListener('keydown', function(e) {
    // Ctrl/Cmd + U for upload
    if ((e.ctrlKey || e.metaKey) && e.key === 'u') {
        e.preventDefault();
        const fileInput = document.getElementById('fileInput');
        if (fileInput) fileInput.click();
    }
    
    // Escape to clear/cancel
    if (e.key === 'Escape') {
        if (analysisInProgress) {
            // Cancel analysis if possible
            analysisInProgress = false;
            hideLoadingState();
        } else {
            // Clear file selection
            clearFile();
        }
    }
});

/**
 * Handle window resize
 */
window.addEventListener('resize', debounce(function() {
    // Adjust layout if needed
    console.log('Window resized');
}, 250));

/**
 * Handle page visibility change
 */
document.addEventListener('visibilitychange', function() {
    if (document.hidden) {
        // Page is hidden
        console.log('Page hidden');
    } else {
        // Page is visible
        console.log('Page visible');
    }
});

// Export functions for global access
window.MedicalImageClassifier = {
    analyzeImage,
    clearFile,
    showNotification,
    formatFileSize,
    validateImageFile,
    exportResults,
    copyToClipboard,
    getModelInfo
};