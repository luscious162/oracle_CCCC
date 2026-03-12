import os
import sys
import gc
import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from pathlib import Path

import torch.nn.functional as F
from torchvision import models, transforms
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                            QLineEdit, QProgressBar, QTextEdit, QMessageBox, 
                            QGroupBox, QTabWidget, QGraphicsView, QGraphicsScene,
                            QRadioButton, QButtonGroup, QFrame, QComboBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QPointF
from PyQt5.QtGui import QImage, QPixmap

# ================= 默认配置区域 =================
SWIN_WEIGHTS_PATH = "swin_extreme_focus.pth"
SIAMESE_WEIGHTS_PATH = "best_siamese.pth"
OUTPUT_CROPS_DIR = "intermediate_crops_data6"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ===============================================

# ==================== Siamese 网络相关 ====================

class ConvBlock(nn.Module):
    """卷积块：Conv -> BN -> ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class VGG16Backbone(nn.Module):
    """VGG16 骨干网络（简化版）"""
    def __init__(self, in_channels=1):
        super(VGG16Backbone, self).__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 64, kernel_size=3, padding=1),
            ConvBlock(64, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            ConvBlock(64, 128, kernel_size=3, padding=1),
            ConvBlock(128, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            ConvBlock(128, 256, kernel_size=3, padding=1),
            ConvBlock(256, 256, kernel_size=3, padding=1),
            ConvBlock(256, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            ConvBlock(256, 512, kernel_size=3, padding=1),
            ConvBlock(512, 512, kernel_size=3, padding=1),
            ConvBlock(512, 512, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x


class SiameseNetwork(nn.Module):
    """Siamese 孪生网络"""
    def __init__(self, in_channels=1):
        super(SiameseNetwork, self).__init__()
        self.backbone = VGG16Backbone(in_channels)
        self.metric = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward_once(self, x):
        return self.backbone(x)

    def forward(self, x1, x2):
        f1 = self.forward_once(x1)
        f2 = self.forward_once(x2)
        diff = torch.abs(f1 - f2)
        output = self.metric(diff)
        return output


def load_siamese_model(weights_path):
    """加载Siamese网络模型"""
    model = SiameseNetwork(in_channels=3).to(DEVICE)
    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Siamese模型加载成功: {weights_path}")
    else:
        print(f"警告: 模型文件 {weights_path} 不存在，使用随机初始化模型")
    model.eval()
    return model


def segment_to_image(segment, target_size=105):
    """将轮廓段转换为105x105的图像用于Siamese网络"""
    if segment is None or len(segment) < 2:
        return None

    segment = np.array(segment)
    min_x, min_y = segment.min(axis=0)
    max_x, max_y = segment.max(axis=0)

    width = max_x - min_x
    height = max_y - min_y

    if width < 1 or height < 1:
        return None

    img = np.zeros((int(height) + 20, int(width) + 20), dtype=np.uint8)

    segment_shifted = segment - np.array([min_x, min_y]) + 10

    points = segment_shifted.astype(np.int32)
    cv2.polylines(img, [points], False, 255, 2)

    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((target_size, target_size), Image.LANCZOS)
    pil_img = pil_img.convert('L')
    pil_img = Image.merge('RGB', [pil_img, pil_img, pil_img])

    return pil_img


def siamese_predict(model, seg1, seg2):
    """使用Siamese网络预测两个轮廓段的匹配度"""
    if seg1 is None or seg2 is None:
        return float('inf')

    img1 = segment_to_image(seg1)
    img2 = segment_to_image(seg2)

    if img1 is None or img2 is None:
        return float('inf')

    transform = transforms.Compose([
        transforms.Resize((105, 105)),
        transforms.ToTensor(),
    ])

    tensor1 = transform(img1).unsqueeze(0).to(DEVICE)
    tensor2 = transform(img2).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor1, tensor2)
        probability = output.item()

    if probability < 0.5:
        return float('inf')
    else:
        similarity_score = probability * 10000
        return similarity_score


# ==================== Grad-CAM 相关函数 ====================

def reshape_transform(tensor):
    """
    针对 torchvision swin_t 的适配: 将 (B, H, W, C) 转换为 (B, C, H, W)
    """
    if len(tensor.shape) == 4:
        result = tensor.permute(0, 3, 1, 2)
    else:
        B, L, C = tensor.shape
        H = W = int(np.sqrt(L))
        result = tensor.transpose(1, 2).reshape(B, C, H, W)
    return result


# ==================== 分类相关函数 ====================

class SwinModel(nn.Module):
    """Swin模型用于分类和Grad-CAM"""
    def __init__(self, weights_path):
        super().__init__()
        base_model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        
        in_features = base_model.head.in_features
        base_model.head = nn.Linear(in_features, 2)
        
        state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=False)
        
        model_dict = base_model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
        base_model.load_state_dict(pretrained_dict, strict=False)
        
        self.model = base_model
        self.features = base_model.features
        self.norm = base_model.norm
    
    def forward(self, x):
        return self.model(x)


def load_swin_model(weights_path):
    """加载Swin模型"""
    model = SwinModel(weights_path)
    model.to(DEVICE).eval()
    return model


def generate_gradcam_heatmap(model, pil_img, target_size):
    """使用GradCAMPlusPlus生成热图"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
    
    target_layers = [model.norm]
    
    with torch.no_grad():
        output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()
    confidence = torch.softmax(output, dim=1)[0][pred_class].item()
    
    targets = [ClassifierOutputTarget(pred_class)]
    
    img_for_show = pil_img.resize((224, 224))
    rgb_img = np.float32(img_for_show) / 255
    
    try:
        with GradCAMPlusPlus(model=model, 
                             target_layers=target_layers, 
                             reshape_transform=reshape_transform) as cam:
            
            grayscale_cam = cam(input_tensor=input_tensor, 
                                targets=targets,
                                aug_smooth=True,
                                eigen_smooth=True)[0, :]
            
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
            
            cam_image = cv2.resize(cam_image, (target_size[1], target_size[0]))
            return cam_image
            
    except Exception as e:
        print(f"Grad-CAM error: {e}")
    
    return None


def infer_single_image(model, pil_img, transform):
    """单图推理"""
    img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda'):
            output = model(img_tensor)
    
    pred = output.argmax(dim=1).item()
    probs = F.softmax(output, dim=1)[0]
    
    return pred, probs.cpu().numpy()


# 后台处理线程 - 批量分类
class BatchInferenceThread(QThread):
    progress_signal = pyqtSignal(int)      
    log_signal = pyqtSignal(str)           
    finished_signal = pyqtSignal(dict) 
    error_signal = pyqtSignal(str)
    image_signal = pyqtSignal(QImage, QImage)

    def __init__(self, folder_path):
        super().__init__()
        self.folder_path = folder_path

    def run(self):
        try:
            os.makedirs(OUTPUT_CROPS_DIR, exist_ok=True)
            self.log_signal.emit(f"🚀 初始化模型 (设备: {DEVICE})...")
            
            swin_model = load_swin_model(SWIN_WEIGHTS_PATH)
            swin_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

            img_paths = list(Path(self.folder_path).glob("*.*"))
            valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
            img_paths = [p for p in img_paths if p.suffix.lower() in valid_exts]
            total_imgs = len(img_paths)
            
            if total_imgs == 0:
                self.error_signal.emit("未在指定文件夹中找到有效的图片！")
                return

            self.log_signal.emit(f"📂 找到 {total_imgs} 张图片。开始分析...")

            results = {
                'bone_count': 0,
                'shell_count': 0,
                'total': total_imgs,
                'predictions': []
            }

            for idx, p in enumerate(img_paths):
                torch.cuda.empty_cache()

                img_bgr = cv2.imread(str(p))
                if img_bgr is None:
                    self.log_signal.emit(f"⚠️ 跳过损坏的图片: {p.name}")
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                
                pred, probs = infer_single_image(swin_model, pil_img, swin_transform)
                heatmap = generate_gradcam_heatmap(swin_model, pil_img, img_bgr.shape[:2])
                
                if heatmap is not None:
                    h_img, w_img, ch = img_rgb.shape
                    bytes_per_line = ch * w_img
                    qt_original = QImage(img_rgb.data, w_img, h_img, bytes_per_line, QImage.Format_RGB888)
                    
                    h_hm, w_hm, ch_hm = heatmap.shape
                    bytes_per_line_hm = ch_hm * w_hm
                    qt_heatmap = QImage(heatmap.copy().data, w_hm, h_hm, bytes_per_line_hm, QImage.Format_RGB888)
                    
                    self.image_signal.emit(qt_original, qt_heatmap)
                
                results['predictions'].append({
                    'file': p.name,
                    'pred': pred,
                    'prob_bone': probs[0],
                    'prob_shell': probs[1]
                })
                
                if pred == 0:
                    results['bone_count'] += 1
                else:
                    results['shell_count'] += 1
                
                self.log_signal.emit(f"处理完毕: {p.name} - 预测: {'Bone' if pred == 0 else 'Shell'} (Bone: {probs[0]:.2f}, Shell: {probs[1]:.2f})")
                
                progress = int(((idx + 1) / total_imgs) * 100)
                self.progress_signal.emit(progress)

            self.finished_signal.emit(results)

        except Exception as e:
            self.error_signal.emit(f"发生错误: {str(e)}")
            import traceback
            traceback.print_exc()


# 后台处理线程 - 单图分类
class SingleImageInferenceThread(QThread):
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    image_signal = pyqtSignal(QImage, QImage)

    def __init__(self, img_path):
        super().__init__()
        self.img_path = img_path

    def run(self):
        try:
            swin_model = load_swin_model(SWIN_WEIGHTS_PATH)
            swin_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

            img_bgr = cv2.imread(self.img_path)
            if img_bgr is None:
                self.error_signal.emit("无法读取图片！")
                return

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            pred, probs = infer_single_image(swin_model, pil_img, swin_transform)
            heatmap = generate_gradcam_heatmap(swin_model, pil_img, img_bgr.shape[:2])
            
            if heatmap is not None:
                h_img, w_img, ch = img_rgb.shape
                bytes_per_line = ch * w_img
                qt_original = QImage(img_rgb.data, w_img, h_img, bytes_per_line, QImage.Format_RGB888)
                
                h_hm, w_hm, ch_hm = heatmap.shape
                bytes_per_line_hm = ch_hm * w_hm
                qt_heatmap = QImage(heatmap.copy().data, w_hm, h_hm, bytes_per_line_hm, QImage.Format_RGB888)
                
                self.image_signal.emit(qt_original, qt_heatmap)
            
            result = {
                'pred': pred,
                'prob_bone': probs[0],
                'prob_shell': probs[1],
                'label': 'Bone' if pred == 0 else 'Shell'
            }
            self.finished_signal.emit(result)

        except Exception as e:
            self.error_signal.emit(f"发生错误: {str(e)}")
            import traceback
            traceback.print_exc()


# ==================== 缀合相关函数 ====================

class SplicingThread(QThread):
    progress_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, img1, img2, contour1, contour2, mode, selected_segments=None, use_siamese=True):
        super().__init__()
        self.img1 = img1
        self.img2 = img2
        self.contour1 = contour1
        self.contour2 = contour2
        self.mode = mode
        self.selected_segments = selected_segments
        self.use_siamese = use_siamese
        self.siamese_model = None

    def run(self):
        try:
            if self.use_siamese and os.path.exists(SIAMESE_WEIGHTS_PATH):
                self.progress_signal.emit("正在加载Siamese网络模型...")
                self.siamese_model = load_siamese_model(SIAMESE_WEIGHTS_PATH)
            
            if self.mode == 'auto':
                result = self.run_auto_splicing()
            else:
                result = self.run_manual_splicing()
            self.finished_signal.emit(result)
        except Exception as e:
            self.error_signal.emit(f"缀合失败: {str(e)}")

    def segment_contour(self, contour):
        epsilon = 0.015 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)

        points = contour.reshape(-1, 2)
        indices = [self.find_closest_point_on_contour(contour, p) for p in approx]
        unique_indices = sorted(list(set(indices)))

        if len(unique_indices) < 2:
            return [points]

        segments = []
        for i in range(len(unique_indices)):
            start_idx = unique_indices[i]
            end_idx = unique_indices[(i + 1) % len(unique_indices)]
            segments.append(self.get_segment_between_points(contour, start_idx, end_idx))
        return segments

    def find_closest_point_on_contour(self, contour, point):
        points = contour.reshape(-1, 2)
        p_coords = [point[0], point[1]] if len(point.shape) == 1 else [point.x(), point.y()]
        distances = np.sqrt(np.sum((points - p_coords) ** 2, axis=1))
        return np.argmin(distances)

    def get_segment_between_points(self, contour, idx1, idx2):
        points = contour.reshape(-1, 2)
        n = len(points)
        start, end = min(idx1, idx2), max(idx1, idx2)

        if (end - start) <= (n - end + start):
            return points[start:end + 1]
        else:
            return np.vstack((points[end:], points[:start + 1]))

    def resample_segment(self, segment, num_points):
        if len(segment) < 2:
            return []
        lengths = np.sqrt(np.sum(np.diff(segment, axis=0) ** 2, axis=1))
        cumulative_lengths = np.insert(np.cumsum(lengths), 0, 0)
        if cumulative_lengths[-1] < 1e-6:
            return np.array([segment[0]] * num_points)

        new_lengths = np.linspace(0, cumulative_lengths[-1], num_points)
        interp_x = np.interp(new_lengths, cumulative_lengths, segment[:, 0])
        interp_y = np.interp(new_lengths, cumulative_lengths, segment[:, 1])
        return np.vstack((interp_x, interp_y)).T

    def compare_segments(self, seg1, seg2):
        resampled1 = self.resample_segment(seg1, 50)
        resampled2 = self.resample_segment(np.flip(seg2, axis=0), 50)

        if len(resampled1) == 0 or len(resampled2) == 0:
            return float('inf'), None

        c1 = np.mean(resampled1, axis=0)
        c2 = np.mean(resampled2, axis=0)
        s1 = resampled1 - c1
        s2 = resampled2 - c2

        H = s1.T @ s2
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = c1 - R @ c2
        transform = np.hstack((R, t.reshape(2, 1)))
        transformed_s2 = (R @ s2.T).T
        error = np.sum((s1 - transformed_s2) ** 2)

        return error, transform

    def run_auto_splicing(self):
        self.progress_signal.emit("正在自动分析轮廓...")
        
        segments1 = self.segment_contour(self.contour1)
        segments2 = self.segment_contour(self.contour2)

        if not segments1 or not segments2:
            raise Exception("无法将轮廓分割为有效的候选段")

        best_match = {'score': float('inf'), 'seg1': None, 'seg2': None, 'transform': None}
        total_comparisons = len(segments1) * len(segments2)

        for i, seg1 in enumerate(segments1):
            for j, seg2 in enumerate(segments2):
                if len(seg1) < 10 or len(seg2) < 10:
                    continue

                score, transform = self.compare_segments(seg1, seg2)
                
                if score >= 10000 and self.siamese_model is not None:
                    siamese_score = siamese_predict(self.siamese_model, seg1, seg2)
                    if siamese_score < score:
                        score = siamese_score

                if score < best_match['score']:
                    best_match = {'score': score, 'seg1': seg1, 'seg2': seg2, 'transform': transform}

                self.progress_signal.emit(f"计算中... {i*len(segments2)+j+1}/{total_comparisons}")

        if best_match['seg1'] is None:
            raise Exception("未能找到任何有效的匹配")

        return {
            'success': True,
            'mode': 'auto',
            'seg1': best_match['seg1'],
            'seg2': best_match['seg2'],
            'transform': best_match['transform'],
            'score': best_match['score']
        }

    def run_manual_splicing(self):
        self.progress_signal.emit("正在处理手动选择的边缘...")
        
        if not self.selected_segments or len(self.selected_segments) != 2:
            raise Exception("请先选择两个要匹配的边缘段")

        seg1 = self.selected_segments[0]
        seg2 = self.selected_segments[1]

        score, transform = self.compare_segments(seg1, seg2)
        
        if score >= 10000 and self.siamese_model is not None:
            siamese_score = siamese_predict(self.siamese_model, seg1, seg2)
            if siamese_score < score:
                score = siamese_score

        return {
            'success': True,
            'mode': 'manual',
            'seg1': seg1,
            'seg2': seg2,
            'transform': transform,
            'score': score
        }

    def create_masked_image(self, img, contour):
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        b, g, r = cv2.split(img)
        return cv2.merge([b, g, r, mask])


# ==================== 主窗口类 ====================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能图像分析系统 - 分类与缀合")
        self.resize(1400, 800)
        self.folder_path = ""
        self.current_image_path = ""
        
        # 缀合相关变量
        self.img1_path, self.img2_path = None, None
        self.img1, self.img2 = None, None
        self.contour1, self.contour2 = None, None
        self.segments1, self.segments2 = [], []
        self.selected_segments = []
        self.is_selecting = False
        
        self.initUI()

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 1px solid #ccc; }
            QTabBar::tab { padding: 10px 20px; font-size: 14px; }
            QTabBar::tab:selected { background-color: #4CAF50; color: white; }
        """)

        self.classify_tab = self.create_classify_tab()
        self.tabs.addTab(self.classify_tab, "📊 分类识别")

        self.splicing_tab = self.create_splicing_tab()
        self.tabs.addTab(self.splicing_tab, "🔗 碎片缀合")

        main_layout.addWidget(self.tabs)

    # ==================== 分类选项卡 ====================
    
    def create_classify_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 模式选择
        mode_group = QGroupBox("处理模式")
        mode_layout = QHBoxLayout()
        
        self.mode_group = QButtonGroup(widget)
        
        self.radio_batch = QRadioButton("📁 批量处理文件夹")
        self.radio_batch.setChecked(True)
        self.radio_single = QRadioButton("🖼️ 单图处理")
        
        self.mode_group.addButton(self.radio_batch, 1)
        self.mode_group.addButton(self.radio_single, 2)
        
        mode_layout.addWidget(self.radio_batch)
        mode_layout.addWidget(self.radio_single)
        
        self.radio_batch.toggled.connect(self.on_mode_changed)
        self.radio_single.toggled.connect(self.on_mode_changed)
        
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        # 批量处理参数区域
        self.batch_group = QGroupBox("批量处理参数")
        batch_layout = QVBoxLayout()
        
        folder_layout = QHBoxLayout()
        self.btn_select_folder = QPushButton("📁 选择图片文件夹")
        self.btn_select_folder.clicked.connect(self.select_folder)
        self.lbl_folder = QLabel("尚未选择文件夹")
        self.lbl_folder.setWordWrap(True)
        folder_layout.addWidget(self.btn_select_folder)
        folder_layout.addWidget(self.lbl_folder)
        batch_layout.addLayout(folder_layout)
        
        self.batch_group.setLayout(batch_layout)
        layout.addWidget(self.batch_group)

        # 单图处理参数区域
        self.single_group = QGroupBox("单图处理")
        single_layout = QVBoxLayout()
        
        img_select_layout = QHBoxLayout()
        self.btn_select_image = QPushButton("🖼️ 选择单张图片")
        self.btn_select_image.clicked.connect(self.select_single_image)
        self.lbl_current_image = QLabel("尚未选择图片")
        self.lbl_current_image.setWordWrap(True)
        img_select_layout.addWidget(self.btn_select_image)
        img_select_layout.addWidget(self.lbl_current_image)
        single_layout.addLayout(img_select_layout)
        
        self.single_group.setLayout(single_layout)
        self.single_group.setVisible(False)
        layout.addWidget(self.single_group)

        # 图像显示区域 - 左右两张图
        image_display_layout = QHBoxLayout()
        
        # 左侧：原图
        left_vbox = QVBoxLayout()
        left_label = QLabel("原拓片")
        left_label.setAlignment(Qt.AlignCenter)
        left_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.lbl_original = QLabel("等待处理...")
        self.lbl_original.setAlignment(Qt.AlignCenter)
        self.lbl_original.setStyleSheet("background-color: #2e2e2e; color: white; border: 2px dashed #666;")
        self.lbl_original.setMinimumSize(400, 350)
        left_vbox.addWidget(left_label)
        left_vbox.addWidget(self.lbl_original)
        
        # 右侧：热图
        right_vbox = QVBoxLayout()
        right_label = QLabel("Grad-CAM 注意力热图")
        right_label.setAlignment(Qt.AlignCenter)
        right_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.lbl_heatmap = QLabel("等待处理...")
        self.lbl_heatmap.setAlignment(Qt.AlignCenter)
        self.lbl_heatmap.setStyleSheet("background-color: #2e2e2e; color: white; border: 2px dashed #666;")
        self.lbl_heatmap.setMinimumSize(400, 350)
        right_vbox.addWidget(right_label)
        right_vbox.addWidget(self.lbl_heatmap)
        
        image_display_layout.addLayout(left_vbox)
        image_display_layout.addLayout(right_vbox)
        layout.addLayout(image_display_layout)

        # 日志和结果区域
        right_layout = QVBoxLayout()
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        right_layout.addWidget(self.progress_bar)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        right_layout.addWidget(self.log_text, stretch=1)

        self.result_label = QLabel("等待处理...")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("padding: 10px; font-size: 14px; background-color: #f0f0f0;")
        right_layout.addWidget(self.result_label)

        self.btn_start = QPushButton("🚀 开始识别")
        self.btn_start.setMinimumHeight(50)
        self.btn_start.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 16px; border-radius: 5px;")
        self.btn_start.clicked.connect(self.start_processing)
        right_layout.addWidget(self.btn_start)

        layout.addLayout(right_layout)
        
        return widget

    def on_mode_changed(self):
        if self.radio_batch.isChecked():
            self.batch_group.setVisible(True)
            self.single_group.setVisible(False)
        else:
            self.batch_group.setVisible(False)
            self.single_group.setVisible(True)

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择扫描件所在文件夹")
        if folder:
            self.folder_path = folder
            self.lbl_folder.setText(self.folder_path)

    def select_single_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.bmp)")
        if path:
            self.current_image_path = path
            self.lbl_current_image.setText(path)
            img = cv2.imread(path)
            if img is not None:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.lbl_original.setPixmap(QPixmap.fromImage(qt_img).scaled(
                    self.lbl_original.width(), self.lbl_original.height(), 
                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.lbl_heatmap.clear()
                self.lbl_heatmap.setText("点击开始按钮生成热图")
                self.result_label.setText("等待处理...")

    def update_images(self, qt_original, qt_heatmap):
        pixmap_orig = QPixmap.fromImage(qt_original).scaled(
            self.lbl_original.width(), self.lbl_original.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lbl_original.setPixmap(pixmap_orig)
        
        pixmap_hm = QPixmap.fromImage(qt_heatmap).scaled(
            self.lbl_heatmap.width(), self.lbl_heatmap.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lbl_heatmap.setPixmap(pixmap_hm)

    def append_log(self, text):
        self.log_text.append(text)
        self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

    def start_processing(self):
        if self.radio_batch.isChecked():
            self.start_batch_processing()
        else:
            self.start_single_processing()

    def start_batch_processing(self):
        if not self.folder_path:
            QMessageBox.warning(self, "提示", "请先选择包含扫描图片的文件夹！")
            return

        self.btn_start.setEnabled(False)
        self.btn_select_folder.setEnabled(False)
        self.progress_bar.setValue(0)
        self.log_text.clear()
        self.lbl_original.clear()
        self.lbl_heatmap.clear()
        self.lbl_original.setText("加载模型中...")
        
        self.thread = BatchInferenceThread(self.folder_path)
        self.thread.progress_signal.connect(self.progress_bar.setValue)
        self.thread.log_signal.connect(self.append_log)
        self.thread.error_signal.connect(self.handle_error)
        self.thread.finished_signal.connect(self.handle_batch_finish)
        self.thread.image_signal.connect(self.update_images)
        self.thread.start()

    def start_single_processing(self):
        if not self.current_image_path:
            QMessageBox.warning(self, "提示", "请先选择一张图片！")
            return

        self.btn_start.setEnabled(False)
        self.progress_bar.setValue(0)
        self.log_text.clear()
        self.lbl_heatmap.setText("加载模型中...")
        
        self.single_thread = SingleImageInferenceThread(self.current_image_path)
        self.single_thread.finished_signal.connect(self.handle_single_finish)
        self.single_thread.error_signal.connect(self.handle_error)
        self.single_thread.image_signal.connect(self.update_images)
        self.single_thread.start()

    def handle_error(self, err_msg):
        QMessageBox.critical(self, "运行错误", err_msg)
        self.reset_ui()

    def handle_batch_finish(self, results):
        self.progress_bar.setValue(100)
        self.append_log("\n" + "="*50)
        self.append_log("✅ 批量处理完成！统计报告如下：")
        self.append_log(f"🦴 Bone 预测数量: {results['bone_count']} 个")
        self.append_log(f"🐚 Shell 预测数量: {results['shell_count']} 个")
        self.append_log(f"📊 总图片数: {results['total']} 张")
        self.append_log("="*50)
        
        self.result_label.setText(f"✅ 完成！Bone: {results['bone_count']} | Shell: {results['shell_count']}")
        self.result_label.setStyleSheet("padding: 10px; font-size: 14px; background-color: #90EE90;")
        self.reset_ui()

    def handle_single_finish(self, result):
        self.progress_bar.setValue(100)
        self.append_log("="*50)
        self.append_log(f"✅ 预测结果: {result['label']}")
        self.append_log(f"   Bone 概率: {result['prob_bone']:.4f}")
        self.append_log(f"   Shell 概率: {result['prob_shell']:.4f}")
        self.append_log("="*50)
        
        self.result_label.setText(f"预测: {result['label']} (Bone: {result['prob_bone']:.2%}, Shell: {result['prob_shell']:.2%})")
        if result['pred'] == 0:
            self.result_label.setStyleSheet("padding: 10px; font-size: 14px; background-color: #87CEEB;")
        else:
            self.result_label.setStyleSheet("padding: 10px; font-size: 14px; background-color: #FFB6C1;")
        self.btn_start.setEnabled(True)

    def reset_ui(self):
        self.btn_start.setEnabled(True)
        self.btn_select_folder.setEnabled(True)

    # ==================== 缀合选项卡 ====================

    def create_splicing_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        mode_group = QGroupBox("缀合模式")
        mode_layout = QHBoxLayout()
        
        self.splice_mode_group = QButtonGroup(widget)
        
        self.radio_auto = QRadioButton("🤖 全自动智能缀合")
        self.radio_auto.setChecked(True)
        self.radio_manual = QRadioButton("✏️ 手动选择边缘缀合")
        
        self.splice_mode_group.addButton(self.radio_auto, 1)
        self.splice_mode_group.addButton(self.radio_manual, 2)
        
        mode_layout.addWidget(self.radio_auto)
        mode_layout.addWidget(self.radio_manual)
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        selection_layout = QHBoxLayout()

        vbox1 = QVBoxLayout()
        self.btn_load1 = QPushButton("上传碎片 A")
        self.btn_load1.clicked.connect(lambda: self.load_splicing_image(1))
        self.btn_load1.setStyleSheet("padding: 10px; font-size: 14px;")
        
        self.img1_label = QLabel("请上传图片")
        self.img1_label.setFrameShape(QFrame.StyledPanel)
        self.img1_label.setMinimumSize(350, 300)
        self.img1_label.setAlignment(Qt.AlignCenter)
        self.img1_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
        
        vbox1.addWidget(self.btn_load1)
        vbox1.addWidget(self.img1_label)
        
        vbox2 = QVBoxLayout()
        self.btn_load2 = QPushButton("上传碎片 B")
        self.btn_load2.clicked.connect(lambda: self.load_splicing_image(2))
        self.btn_load2.setStyleSheet("padding: 10px; font-size: 14px;")
        
        self.img2_label = QLabel("请上传图片")
        self.img2_label.setFrameShape(QFrame.StyledPanel)
        self.img2_label.setMinimumSize(350, 300)
        self.img2_label.setAlignment(Qt.AlignCenter)
        self.img2_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
        
        vbox2.addWidget(self.btn_load2)
        vbox2.addWidget(self.img2_label)

        selection_layout.addLayout(vbox1)
        selection_layout.addLayout(vbox2)
        layout.addLayout(selection_layout)

        button_layout = QHBoxLayout()
        
        self.btn_detect_edges = QPushButton("🔍 智能识别拓片边缘")
        self.btn_detect_edges.clicked.connect(self.detect_edges)
        self.btn_detect_edges.setStyleSheet("padding: 10px; font-size: 14px; background-color: #2196F3; color: white;")
        
        self.btn_start_splice = QPushButton("🚀 开始缀合")
        self.btn_start_splice.clicked.connect(self.start_splicing)
        self.btn_start_splice.setStyleSheet("padding: 10px; font-size: 14px; background-color: #4CAF50; color: white;")
        
        self.btn_reset_splice = QPushButton("🔄 重置")
        self.btn_reset_splice.clicked.connect(self.reset_splicing)
        self.btn_reset_splice.setStyleSheet("padding: 10px; font-size: 14px;")
        
        button_layout.addWidget(self.btn_detect_edges)
        button_layout.addWidget(self.btn_start_splice)
        button_layout.addWidget(self.btn_reset_splice)
        layout.addLayout(button_layout)

        self.splice_status_label = QLabel("请先上传两个碎片图像")
        self.splice_status_label.setAlignment(Qt.AlignCenter)
        self.splice_status_label.setStyleSheet("padding: 10px; font-size: 14px; color: #666;")
        layout.addWidget(self.splice_status_label)

        result_group = QGroupBox("缀合结果")
        result_layout = QVBoxLayout()
        
        self.result_view = QGraphicsView()
        self.result_scene = QGraphicsScene()
        self.result_view.setScene(self.result_scene)
        self.result_view.setMinimumSize(700, 300)
        
        result_layout.addWidget(self.result_view)
        result_group.setLayout(result_layout)
        layout.addWidget(result_group)

        return widget

    def load_splicing_image(self, img_var):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.bmp)")
        if not path:
            return

        if img_var == 1:
            self.img1_path = path
            self.img1 = cv2.imread(self.img1_path)
            self.display_image(self.img1, self.img1_label)
        else:
            self.img2_path = path
            self.img2 = cv2.imread(self.img2_path)
            self.display_image(self.img2, self.img2_label)

    def display_image(self, cv_img, label):
        qt_img = self.convert_cv_to_qt(cv_img)
        label.setPixmap(QPixmap.fromImage(qt_img).scaled(label.width(), label.height(), Qt.KeepAspectRatio,
                                                         Qt.SmoothTransformation))

    def convert_cv_to_qt(self, cv_img, is_bgra=False):
        if is_bgra:
            h, w, ch = cv_img.shape
            bytes_per_line = ch * w
            return QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_ARGB32)
        else:
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            return QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)

    def get_largest_contour(self, cv_img):
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    def detect_edges(self):
        if self.img1 is None or self.img2 is None:
            QMessageBox.warning(self, "错误", "请先上传两个碎片图像。")
            return

        self.splice_status_label.setText("正在智能识别拓片边缘...")
        
        self.contour1 = self.get_largest_contour(self.img1)
        self.contour2 = self.get_largest_contour(self.img2)
        
        if self.contour1 is None or self.contour2 is None:
            QMessageBox.critical(self, "错误", "无法从图像中提取轮廓。")
            return

        self.segments1 = self.segment_contour(self.contour1)
        self.segments2 = self.segment_contour(self.contour2)

        self.display_contour_with_segments(self.contour1, self.segments1, self.img1_label)
        self.display_contour_with_segments(self.contour2, self.segments2, self.img2_label)

        if self.radio_manual.isChecked():
            self.splice_status_label.setText("边缘识别完成！现在请点击图像选择要匹配的两个边缘段")
            self.enable_manual_selection()
        else:
            self.splice_status_label.setText(f"边缘识别完成！碎片A: {len(self.segments1)} 段, 碎片B: {len(self.segments2)} 段")

    def segment_contour(self, contour):
        epsilon = 0.015 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)

        points = contour.reshape(-1, 2)
        indices = [self.find_closest_point_on_contour(contour, p) for p in approx]
        unique_indices = sorted(list(set(indices)))

        if len(unique_indices) < 2:
            return [points]

        segments = []
        for i in range(len(unique_indices)):
            start_idx = unique_indices[i]
            end_idx = unique_indices[(i + 1) % len(unique_indices)]
            segments.append(self.get_segment_between_points(contour, start_idx, end_idx))
        return segments

    def find_closest_point_on_contour(self, contour, point):
        points = contour.reshape(-1, 2)
        p_coords = [point[0], point[1]] if len(point.shape) == 1 else [point.x(), point.y()]
        distances = np.sqrt(np.sum((points - p_coords) ** 2, axis=1))
        return np.argmin(distances)

    def get_segment_between_points(self, contour, idx1, idx2):
        points = contour.reshape(-1, 2)
        n = len(points)
        start, end = min(idx1, idx2), max(idx1, idx2)

        if (end - start) <= (n - end + start):
            return points[start:end + 1]
        else:
            return np.vstack((points[end:], points[:start + 1]))

    def display_contour_with_segments(self, contour, segments, label):
        display_img = self.img1.copy() if label == self.img1_label else self.img2.copy()
        
        cv2.drawContours(display_img, [contour], -1, (0, 255, 0), 2)
        
        colors = [(255, 0, 0), (0, 255, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
        for i, seg in enumerate(segments):
            if len(seg) > 1:
                color = colors[i % len(colors)]
                for j in range(len(seg) - 1):
                    cv2.line(display_img, tuple(seg[j].astype(int)), tuple(seg[j+1].astype(int)), color, 3)
        
        self.display_image(display_img, label)

    def enable_manual_selection(self):
        self.selected_segments = []
        self.is_selecting = True
        
        self.img1_label.installEventFilter(self)
        self.img2_label.installEventFilter(self)

    def eventFilter(self, obj, event):
        if self.is_selecting:
            if obj == self.img1_label and event.type() == event.MouseButtonPress:
                self.handle_segment_click(event, 1)
                return True
            elif obj == self.img2_label and event.type() == event.MouseButtonPress:
                self.handle_segment_click(event, 2)
                return True
        return super().eventFilter(obj, event)

    def handle_segment_click(self, event, img_id):
        if not self.is_selecting or not hasattr(self, 'segments1') or not self.segments1:
            return

        pos = event.pos()
        
        img = self.img1 if img_id == 1 else self.img2
        contour = self.contour1 if img_id == 1 else self.contour2
        segments = self.segments1 if img_id == 1 else self.segments2
        
        pixmap = self.img1_label.pixmap()
        if pixmap is None:
            return
            
        label_width = self.img1_label.width()
        label_height = self.img1_label.height()
        img_height, img_width = img.shape[:2]
        
        scale = min(label_width / img_width, label_height / img_height)
        display_width = int(img_width * scale)
        display_height = int(img_height * scale)
        
        offset_x = (label_width - display_width) // 2
        offset_y = (label_height - display_height) // 2
        
        img_x = int((pos.x() - offset_x) / scale)
        img_y = int((pos.y() - offset_y) / scale)
        
        if img_x < 0 or img_x >= img_width or img_y < 0 or img_y >= img_height:
            return
            
        click_point = np.array([img_x, img_y])
        
        min_dist = float('inf')
        closest_idx = 0
        
        for i, seg in enumerate(segments):
            for point in seg:
                dist = np.linalg.norm(point - click_point)
                if dist < min_dist:
                    min_dist = dist
                    closest_idx = i
        
        if min_dist < 100:
            selected_seg = segments[closest_idx]
            
            if img_id == 1:
                self.selected_segments.append(selected_seg)
                self.highlight_selected_segment(selected_seg, self.img1_label, self.img1, self.contour1, (255, 0, 0))
            else:
                self.selected_segments.append(selected_seg)
                self.highlight_selected_segment(selected_seg, self.img2_label, self.img2, self.contour2, (0, 0, 255))
            
            self.splice_status_label.setText(f"已选择 {len(self.selected_segments)}/2 个边缘段")
            
            if len(self.selected_segments) >= 2:
                self.is_selecting = False
                self.splice_status_label.setText("已选择两个边缘段，请点击「开始缀合」")

    def highlight_selected_segment(self, segment, label, original_img, contour, color):
        display_img = original_img.copy()
        
        cv2.drawContours(display_img, [contour], -1, (0, 255, 0), 2)
        
        if len(segment) > 1:
            for j in range(len(segment) - 1):
                cv2.line(display_img, tuple(segment[j].astype(int)), tuple(segment[j+1].astype(int)), color, 5)
        
        self.display_image(display_img, label)

    def start_splicing(self):
        if self.img1 is None or self.img2 is None:
            QMessageBox.warning(self, "错误", "请先上传两个碎片图像。")
            return

        if self.contour1 is None or self.contour2 is None:
            QMessageBox.warning(self, "错误", "请先点击「智能识别拓片边缘」按钮。")
            return

        mode = 'auto' if self.radio_auto.isChecked() else 'manual'
        
        if mode == 'manual' and len(self.selected_segments) < 2:
            QMessageBox.warning(self, "错误", "请先在两个图像上各选择一个边缘段。")
            return

        self.splice_status_label.setText("正在处理...")
        self.btn_start_splice.setEnabled(False)

        self.splice_thread = SplicingThread(
            self.img1, self.img2, 
            self.contour1, self.contour2,
            mode,
            self.selected_segments if mode == 'manual' else None,
            use_siamese=True
        )
        self.splice_thread.progress_signal.connect(self.splice_status_label.setText)
        self.splice_thread.finished_signal.connect(self.handle_splice_finish)
        self.splice_thread.error_signal.connect(self.handle_splice_error)
        self.splice_thread.start()

    def handle_splice_finish(self, result):
        self.btn_start_splice.setEnabled(True)
        
        if not result.get('success'):
            QMessageBox.warning(self, "提示", result.get('message', '缀合失败'))
            return

        canvas = self.stitch_images(result['transform'], result['seg1'])
        
        self.display_result(canvas)
        
        mode_str = "全自动" if result['mode'] == 'auto' else "手动选择"
        self.splice_status_label.setText(f"✅ {mode_str}缀合完成！匹配得分: {result['score']:.2f}")

    def handle_splice_error(self, err_msg):
        self.btn_start_splice.setEnabled(True)
        QMessageBox.critical(self, "错误", err_msg)
        self.splice_status_label.setText("缀合失败")

    def stitch_images(self, transform, anchor_segment, gap=5.0):
        masked1 = self.create_masked_image(self.img1, self.contour1)
        masked2 = self.create_masked_image(self.img2, self.contour2)

        h1, w1 = masked1.shape[:2]
        h2, w2 = masked2.shape[:2]

        c1 = np.mean(anchor_segment, axis=0)
        p1 = cv2.perspectiveTransform(np.array([[c1]]), np.vstack((transform, [0, 0, 1])))[0][0]
        offset_vec = c1 - p1
        norm_vec = offset_vec / (np.linalg.norm(offset_vec) + 1e-6)

        M = np.copy(transform)
        M[0, 2] += norm_vec[0] * gap
        M[1, 2] += norm_vec[1] * gap

        corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
        transformed_corners2 = cv2.transform(np.array([corners2]), M)[0]

        all_corners = np.vstack((np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]), transformed_corners2))

        x_min, y_min = np.min(all_corners, axis=0)
        x_max, y_max = np.max(all_corners, axis=0)

        offset_transform = np.float32([[1, 0, -x_min], [0, 1, -y_min]])

        canvas_width = int(x_max - x_min)
        canvas_height = int(y_max - y_min)

        final_transform2 = offset_transform @ np.vstack((M, [0, 0, 1]))
        warped_masked2 = cv2.warpAffine(masked2, final_transform2[:2, :], (canvas_width, canvas_height))
        warped_masked1 = cv2.warpAffine(masked1, offset_transform, (canvas_width, canvas_height))

        canvas = warped_masked1
        alpha2 = warped_masked2[:, :, 3] / 255.0
        for c in range(0, 3):
            canvas[:, :, c] = canvas[:, :, c] * (1 - alpha2) + warped_masked2[:, :, c] * alpha2
        canvas[:, :, 3] = np.maximum(canvas[:, :, 3], warped_masked2[:, :, 3])

        return canvas

    def create_masked_image(self, img, contour):
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        b, g, r = cv2.split(img)
        return cv2.merge([b, g, r, mask])

    def display_result(self, canvas):
        self.result_scene.clear()
        qt_img = self.convert_cv_to_qt(canvas, is_bgra=True)
        pixmap = QPixmap.fromImage(qt_img)
        self.result_scene.addPixmap(pixmap)
        self.result_view.fitInView(self.result_scene.itemsBoundingRect(), Qt.KeepAspectRatio)

    def reset_splicing(self):
        self.img1, self.img2 = None, None
        self.img1_path, self.img2_path = None, None
        self.contour1, self.contour2 = None, None
        self.segments1, self.segments2 = [], []
        self.selected_segments = []
        self.is_selecting = False
        
        self.img1_label.setText("请上传图片")
        self.img2_label.setText("请上传图片")
        self.img1_label.setPixmap(QPixmap())
        self.img2_label.setPixmap(QPixmap())
        self.splice_status_label.setText("请先上传两个碎片图像")
        self.result_scene.clear()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
