class DreamReconstructorApp {
    constructor() {
        this.apiBaseUrl = '/api';
        this.canvas = null;
        this.ctx = null;
        this.isDrawing = false;
        this.lastX = 0;
        this.lastY = 0;
        
        this.currentColor = '#000000';
        this.currentBrushSize = 10;
        this.currentBrushType = 'brush';
        
        this.styleRatio = 0.5;
        this.selectedScene = 'auto';
        this.autoTransform = false;
        this.transformTimeout = null;
        
        this.history = [];
        this.maxHistory = 20;
        
        this.isComparing = false;
        this.currentResult = null;
        this.currentSketch = null;
        
        this.init();
    }
    
    async init() {
        console.log('梦境重构器初始化中...');
        
        this.initCanvas();
        this.initEventListeners();
        await this.loadSceneTypes();
        await this.checkBackendStatus();
        
        setTimeout(() => {
            this.hideLoading();
            console.log('梦境重构器初始化完成！');
        }, 1000);
    }
    
    hideLoading() {
        const loadingOverlay = document.getElementById('loadingOverlay');
        if (loadingOverlay) {
            loadingOverlay.classList.add('hidden');
            setTimeout(() => {
                loadingOverlay.style.display = 'none';
            }, 500);
        }
    }
    
    initCanvas() {
        this.canvas = document.getElementById('sketchCanvas');
        this.ctx = this.canvas.getContext('2d');
        
        const container = this.canvas.parentElement;
        const containerWidth = container.clientWidth;
        const containerHeight = container.clientHeight;
        
        const canvasSize = Math.min(containerWidth - 40, containerHeight - 40, 512);
        
        this.canvas.width = canvasSize;
        this.canvas.height = canvasSize;
        
        this.ctx.fillStyle = '#ffffff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
        
        window.addEventListener('resize', () => this.resizeCanvas());
    }
    
    resizeCanvas() {
        const container = this.canvas.parentElement;
        const containerWidth = container.clientWidth;
        const containerHeight = container.clientHeight;
        
        const canvasSize = Math.min(containerWidth - 40, containerHeight - 40, 512);
        
        const imageData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        
        this.canvas.width = canvasSize;
        this.canvas.height = canvasSize;
        
        this.ctx.fillStyle = '#ffffff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        
        this.ctx.putImageData(imageData, 0, 0);
        
        this.ctx.lineCap = 'round';
        this.ctx.lineJoin = 'round';
    }
    
    initEventListeners() {
        this.canvas.addEventListener('mousedown', (e) => this.startDrawing(e));
        this.canvas.addEventListener('mousemove', (e) => this.draw(e));
        this.canvas.addEventListener('mouseup', () => this.stopDrawing());
        this.canvas.addEventListener('mouseleave', () => this.stopDrawing());
        
        this.canvas.addEventListener('touchstart', (e) => this.startDrawing(e));
        this.canvas.addEventListener('touchmove', (e) => this.draw(e));
        this.canvas.addEventListener('touchend', () => this.stopDrawing());
        
        document.getElementById('clearBtn').addEventListener('click', () => this.clearCanvas());
        document.getElementById('sampleBtn').addEventListener('click', () => this.loadSampleSketch());
        
        document.getElementById('colorPicker').addEventListener('input', (e) => {
            this.setColor(e.target.value);
        });
        
        document.querySelectorAll('.color-preset').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const color = e.target.dataset.color;
                this.setColor(color);
            });
        });
        
        const brushSizeSlider = document.getElementById('brushSize');
        const brushSizeValue = document.getElementById('brushSizeValue');
        brushSizeSlider.addEventListener('input', (e) => {
            this.currentBrushSize = parseInt(e.target.value);
            brushSizeValue.textContent = this.currentBrushSize;
        });
        
        document.querySelectorAll('.brush-type').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const type = e.currentTarget.dataset.type;
                this.setBrushType(type);
            });
        });
        
        const styleSlider = document.getElementById('styleSlider');
        const styleValue = document.getElementById('styleValue');
        const sliderThumb = document.getElementById('sliderThumb');
        const sliderFill = document.getElementById('sliderFill');
        
        styleSlider.addEventListener('input', (e) => {
            const value = parseInt(e.target.value);
            this.styleRatio = value / 100;
            styleValue.textContent = `${value}%`;
            
            sliderThumb.style.left = `${value}%`;
            sliderFill.style.width = `${value}%`;
            
            if (this.autoTransform && this.currentResult) {
                this.scheduleTransform();
            }
        });
        
        document.getElementById('transformBtn').addEventListener('click', () => this.transform());
        
        document.getElementById('autoTransform').addEventListener('change', (e) => {
            this.autoTransform = e.target.checked;
            if (this.autoTransform) {
                this.showToast('实时转换已开启，绘制完成后将自动转换', 'info');
            }
        });
        
        document.getElementById('downloadBtn').addEventListener('click', () => this.downloadResult());
        document.getElementById('compareBtn').addEventListener('click', () => this.toggleCompare());
        
        document.getElementById('clearHistoryBtn').addEventListener('click', () => this.clearHistory());
    }
    
    async loadSceneTypes() {
        try {
            const response = await fetch(`${this.apiBaseUrl}/scene-types`);
            const data = await response.json();
            
            if (data.status === 'success') {
                this.renderSceneTypes(data.scene_types);
            }
        } catch (error) {
            console.error('加载场景类型失败:', error);
            this.renderDefaultSceneTypes();
        }
    }
    
    renderSceneTypes(sceneTypes) {
        const container = document.getElementById('sceneOptions');
        container.innerHTML = '';
        
        const icons = {
            'mountain': '🏔️',
            'ocean': '🌊',
            'forest': '🌲',
            'sunset': '🌅',
            'night': '🌙',
            'auto': '🤖'
        };
        
        sceneTypes.forEach(scene => {
            const btn = document.createElement('button');
            btn.className = `scene-option ${scene.id === 'auto' ? 'active' : ''}`;
            btn.dataset.scene = scene.id;
            btn.innerHTML = `
                <div class="scene-option-icon">${icons[scene.id] || '🖼️'}</div>
                <div class="scene-option-name">${scene.name}</div>
            `;
            btn.title = scene.description;
            
            btn.addEventListener('click', () => {
                document.querySelectorAll('.scene-option').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                this.selectedScene = scene.id;
                
                if (this.autoTransform && this.currentResult) {
                    this.transform();
                }
            });
            
            container.appendChild(btn);
        });
    }
    
    renderDefaultSceneTypes() {
        const defaultScenes = [
            { id: 'auto', name: '自动检测', icon: '🤖' },
            { id: 'mountain', name: '山脉', icon: '🏔️' },
            { id: 'ocean', name: '海洋', icon: '🌊' },
            { id: 'forest', name: '森林', icon: '🌲' },
            { id: 'sunset', name: '日落', icon: '🌅' },
            { id: 'night', name: '夜景', icon: '🌙' }
        ];
        
        const container = document.getElementById('sceneOptions');
        container.innerHTML = '';
        
        defaultScenes.forEach(scene => {
            const btn = document.createElement('button');
            btn.className = `scene-option ${scene.id === 'auto' ? 'active' : ''}`;
            btn.dataset.scene = scene.id;
            btn.innerHTML = `
                <div class="scene-option-icon">${scene.icon}</div>
                <div class="scene-option-name">${scene.name}</div>
            `;
            
            btn.addEventListener('click', () => {
                document.querySelectorAll('.scene-option').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                this.selectedScene = scene.id;
            });
            
            container.appendChild(btn);
        });
    }
    
    async checkBackendStatus() {
        try {
            const response = await fetch(`${this.apiBaseUrl}/health`);
            const data = await response.json();
            
            if (data.status === 'ok') {
                console.log('后端服务运行正常:', data.message);
            }
        } catch (error) {
            console.warn('无法连接到后端服务，将使用模拟模式');
        }
    }
    
    setColor(color) {
        this.currentColor = color;
        this.currentBrushType = 'brush';
        
        document.getElementById('colorPicker').value = color;
        
        document.querySelectorAll('.color-preset').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.color === color);
        });
        
        document.querySelectorAll('.brush-type').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.type === 'brush');
        });
    }
    
    setBrushType(type) {
        this.currentBrushType = type;
        
        document.querySelectorAll('.brush-type').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.type === type);
        });
    }
    
    startDrawing(e) {
        e.preventDefault();
        this.isDrawing = true;
        
        const pos = this.getMousePos(e);
        this.lastX = pos.x;
        this.lastY = pos.y;
        
        if (this.currentBrushType === 'fill') {
            this.floodFill(Math.floor(pos.x), Math.floor(pos.y));
            this.isDrawing = false;
        }
    }
    
    draw(e) {
        if (!this.isDrawing) return;
        e.preventDefault();
        
        const pos = this.getMousePos(e);
        
        this.ctx.beginPath();
        this.ctx.moveTo(this.lastX, this.lastY);
        this.ctx.lineTo(pos.x, pos.y);
        
        if (this.currentBrushType === 'eraser') {
            this.ctx.strokeStyle = '#ffffff';
            this.ctx.lineWidth = this.currentBrushSize * 2;
        } else {
            this.ctx.strokeStyle = this.currentColor;
            this.ctx.lineWidth = this.currentBrushSize;
        }
        
        this.ctx.stroke();
        
        this.lastX = pos.x;
        this.lastY = pos.y;
    }
    
    stopDrawing() {
        if (this.isDrawing) {
            this.isDrawing = false;
            
            if (this.autoTransform) {
                this.scheduleTransform();
            }
        }
    }
    
    getMousePos(e) {
        const rect = this.canvas.getBoundingClientRect();
        let clientX, clientY;
        
        if (e.touches) {
            clientX = e.touches[0].clientX;
            clientY = e.touches[0].clientY;
        } else {
            clientX = e.clientX;
            clientY = e.clientY;
        }
        
        return {
            x: (clientX - rect.left) * (this.canvas.width / rect.width),
            y: (clientY - rect.top) * (this.canvas.height / rect.height)
        };
    }
    
    floodFill(x, y) {
        const imageData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        const data = imageData.data;
        const width = this.canvas.width;
        const height = this.canvas.height;
        
        const targetColor = this.getPixelColor(data, width, x, y);
        const fillColor = this.hexToRgb(this.currentColor);
        
        if (this.colorsMatch(targetColor, fillColor)) return;
        
        const stack = [[x, y]];
        
        while (stack.length > 0) {
            const [cx, cy] = stack.pop();
            
            if (cx < 0 || cx >= width || cy < 0 || cy >= height) continue;
            
            const currentColor = this.getPixelColor(data, width, cx, cy);
            
            if (!this.colorsMatch(currentColor, targetColor, 30)) continue;
            
            this.setPixelColor(data, width, cx, cy, fillColor);
            
            stack.push([cx + 1, cy]);
            stack.push([cx - 1, cy]);
            stack.push([cx, cy + 1]);
            stack.push([cx, cy - 1]);
        }
        
        this.ctx.putImageData(imageData, 0, 0);
    }
    
    getPixelColor(data, width, x, y) {
        const idx = (y * width + x) * 4;
        return {
            r: data[idx],
            g: data[idx + 1],
            b: data[idx + 2],
            a: data[idx + 3]
        };
    }
    
    setPixelColor(data, width, x, y, color) {
        const idx = (y * width + x) * 4;
        data[idx] = color.r;
        data[idx + 1] = color.g;
        data[idx + 2] = color.b;
        data[idx + 3] = 255;
    }
    
    colorsMatch(c1, c2, tolerance = 0) {
        return Math.abs(c1.r - c2.r) <= tolerance &&
               Math.abs(c1.g - c2.g) <= tolerance &&
               Math.abs(c1.b - c2.b) <= tolerance;
    }
    
    hexToRgb(hex) {
        const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
        return result ? {
            r: parseInt(result[1], 16),
            g: parseInt(result[2], 16),
            b: parseInt(result[3], 16)
        } : null;
    }
    
    clearCanvas() {
        this.ctx.fillStyle = '#ffffff';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
        
        this.showToast('画布已清空', 'info');
    }
    
    loadSampleSketch() {
        const samples = [
            this.drawMountainSample,
            this.drawOceanSample,
            this.drawForestSample
        ];
        
        const sampleFunc = samples[Math.floor(Math.random() * samples.length)];
        sampleFunc.call(this);
        
        this.showToast('示例涂鸦已加载，点击"重构梦境"查看效果', 'info');
    }
    
    drawMountainSample() {
        this.clearCanvas();
        this.ctx.strokeStyle = '#000000';
        this.ctx.lineWidth = 3;
        
        this.ctx.beginPath();
        this.ctx.moveTo(50, 400);
        this.ctx.lineTo(150, 200);
        this.ctx.lineTo(250, 350);
        this.ctx.lineTo(350, 150);
        this.ctx.lineTo(450, 300);
        this.ctx.lineTo(500, 400);
        this.ctx.stroke();
        
        this.ctx.strokeStyle = '#FFD700';
        this.ctx.beginPath();
        this.ctx.arc(400, 80, 40, 0, Math.PI * 2);
        this.ctx.stroke();
    }
    
    drawOceanSample() {
        this.clearCanvas();
        
        this.ctx.fillStyle = '#87CEEB';
        this.ctx.fillRect(0, 0, 512, 200);
        
        this.ctx.fillStyle = '#0000FF';
        this.ctx.fillRect(0, 200, 512, 312);
        
        this.ctx.strokeStyle = '#FFFFFF';
        this.ctx.lineWidth = 2;
        for (let i = 0; i < 5; i++) {
            this.ctx.beginPath();
            this.ctx.moveTo(0, 250 + i * 40);
            for (let x = 0; x < 512; x += 20) {
                this.ctx.lineTo(x, 250 + i * 40 + Math.sin(x * 0.05 + i) * 10);
            }
            this.ctx.stroke();
        }
        
        this.ctx.fillStyle = '#FFD700';
        this.ctx.beginPath();
        this.ctx.arc(100, 80, 30, 0, Math.PI * 2);
        this.ctx.fill();
    }
    
    drawForestSample() {
        this.clearCanvas();
        
        this.ctx.fillStyle = '#228B22';
        this.ctx.fillRect(0, 350, 512, 162);
        
        const treePositions = [80, 180, 280, 380, 450];
        
        treePositions.forEach((x, i) => {
            const height = 150 + Math.random() * 50;
            
            this.ctx.fillStyle = '#8B4513';
            this.ctx.fillRect(x - 10, 350 - height * 0.3, 20, height * 0.3 + 20);
            
            this.ctx.fillStyle = i % 2 === 0 ? '#006400' : '#228B22';
            this.ctx.beginPath();
            this.ctx.moveTo(x, 350 - height);
            this.ctx.lineTo(x - 50, 350 - height * 0.3);
            this.ctx.lineTo(x + 50, 350 - height * 0.3);
            this.ctx.closePath();
            this.ctx.fill();
        });
    }
    
    scheduleTransform() {
        if (this.transformTimeout) {
            clearTimeout(this.transformTimeout);
        }
        
        this.transformTimeout = setTimeout(() => {
            this.transform();
        }, 500);
    }
    
    async transform() {
        if (this.isCanvasEmpty()) {
            this.showToast('请先在画布上绘制一些内容', 'warning');
            return;
        }
        
        this.showTransforming(true);
        
        try {
            const sketchBase64 = this.canvas.toDataURL('image/png');
            this.currentSketch = sketchBase64;
            
            const requestData = {
                sketch: sketchBase64,
                style_ratio: this.styleRatio,
                scene_type: this.selectedScene === 'auto' ? null : this.selectedScene
            };
            
            const response = await fetch(`${this.apiBaseUrl}/reconstruct`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestData)
            });
            
            const data = await response.json();
            
            if (data.status === 'success') {
                this.displayResult(data);
                this.addToHistory(data);
            } else {
                throw new Error(data.error || '转换失败');
            }
        } catch (error) {
            console.error('转换失败:', error);
            this.showToast('转换失败: ' + error.message, 'error');
        } finally {
            this.showTransforming(false);
        }
    }
    
    isCanvasEmpty() {
        const imageData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        const data = imageData.data;
        
        for (let i = 0; i < data.length; i += 4) {
            if (data[i] !== 255 || data[i + 1] !== 255 || data[i + 2] !== 255) {
                return false;
            }
        }
        
        return true;
    }
    
    showTransforming(show) {
        const statusElement = document.getElementById('transformStatus');
        const transformBtn = document.getElementById('transformBtn');
        
        if (show) {
            statusElement.style.display = 'flex';
            transformBtn.disabled = true;
        } else {
            statusElement.style.display = 'none';
            transformBtn.disabled = false;
        }
    }
    
    displayResult(data) {
        this.currentResult = data;
        
        const placeholder = document.getElementById('resultPlaceholder');
        const container = document.getElementById('resultImageContainer');
        const resultImage = document.getElementById('resultImage');
        const resultInfo = document.getElementById('resultInfo');
        
        placeholder.style.display = 'none';
        container.style.display = 'flex';
        resultInfo.style.display = 'grid';
        
        resultImage.src = data.result;
        
        if (data.features) {
            document.getElementById('detectedScene').textContent = this.getSceneName(data.scene_type);
            document.getElementById('dominantColor').textContent = this.getColorName(data.features.dominant_color);
            document.getElementById('lineDensity').textContent = (data.features.line_density * 100).toFixed(1) + '%';
        }
        
        document.getElementById('downloadBtn').disabled = false;
        document.getElementById('compareBtn').disabled = false;
        
        this.showToast('梦境重构完成！', 'success');
    }
    
    getSceneName(sceneId) {
        const names = {
            'mountain': '山脉',
            'ocean': '海洋',
            'forest': '森林',
            'sunset': '日落',
            'night': '夜景'
        };
        return names[sceneId] || sceneId;
    }
    
    getColorName(colorId) {
        const names = {
            'red': '红色',
            'green': '绿色',
            'blue': '蓝色',
            'black': '黑色',
            'white': '白色',
            'neutral': '中性色'
        };
        return names[colorId] || colorId;
    }
    
    addToHistory(data) {
        const historyItem = {
            id: Date.now(),
            result: data.result,
            sketch: this.currentSketch,
            style_ratio: data.style_ratio,
            scene_type: data.scene_type,
            timestamp: new Date().toLocaleString()
        };
        
        this.history.unshift(historyItem);
        
        if (this.history.length > this.maxHistory) {
            this.history.pop();
        }
        
        this.renderHistory();
    }
    
    renderHistory() {
        const historySection = document.getElementById('historySection');
        const historyGrid = document.getElementById('historyGrid');
        
        if (this.history.length === 0) {
            historySection.style.display = 'none';
            return;
        }
        
        historySection.style.display = 'block';
        historyGrid.innerHTML = '';
        
        this.history.forEach(item => {
            const div = document.createElement('div');
            div.className = 'history-item';
            div.innerHTML = `
                <img src="${item.result}" alt="历史记录">
                <div class="history-item-overlay">
                    ${this.getSceneName(item.scene_type)} · ${(item.style_ratio * 100).toFixed(0)}%
                </div>
            `;
            
            div.addEventListener('click', () => {
                const placeholder = document.getElementById('resultPlaceholder');
                const container = document.getElementById('resultImageContainer');
                const resultImage = document.getElementById('resultImage');
                
                placeholder.style.display = 'none';
                container.style.display = 'flex';
                resultImage.src = item.result;
                
                this.currentResult = item;
                this.currentSketch = item.sketch;
                
                document.getElementById('downloadBtn').disabled = false;
                document.getElementById('compareBtn').disabled = false;
            });
            
            historyGrid.appendChild(div);
        });
    }
    
    clearHistory() {
        this.history = [];
        this.renderHistory();
        this.showToast('历史记录已清空', 'info');
    }
    
    downloadResult() {
        if (!this.currentResult) return;
        
        const link = document.createElement('a');
        link.download = `dream-reconstructor-${Date.now()}.png`;
        link.href = this.currentResult.result;
        link.click();
        
        this.showToast('图片已下载', 'success');
    }
    
    toggleCompare() {
        if (!this.currentSketch) return;
        
        this.isComparing = !this.isComparing;
        
        const overlay = document.getElementById('resultOverlay');
        const sketchOverlay = document.getElementById('sketchOverlay');
        const compareBtn = document.getElementById('compareBtn');
        
        if (this.isComparing) {
            sketchOverlay.src = this.currentSketch;
            overlay.style.display = 'flex';
            compareBtn.innerHTML = '<span class="btn-icon">🔄</span> 显示结果';
        } else {
            overlay.style.display = 'none';
            compareBtn.innerHTML = '<span class="btn-icon">🔄</span> 对比';
        }
    }
    
    showToast(message, type = 'info') {
        const container = document.getElementById('toastContainer');
        
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.innerHTML = `
            <span class="toast-icon">${this.getToastIcon(type)}</span>
            <span class="toast-message">${message}</span>
        `;
        
        container.appendChild(toast);
        
        setTimeout(() => {
            toast.style.animation = 'slideIn 0.3s ease reverse';
            setTimeout(() => {
                toast.remove();
            }, 300);
        }, 3000);
    }
    
    getToastIcon(type) {
        const icons = {
            'success': '✅',
            'error': '❌',
            'warning': '⚠️',
            'info': 'ℹ️'
        };
        return icons[type] || icons['info'];
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.app = new DreamReconstructorApp();
});
