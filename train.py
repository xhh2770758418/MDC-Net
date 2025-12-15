import torch
import torchaudio
import torch.nn as nn
import numpy as np
import torchvision
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import os
import pandas as pd
import librosa
import warnings
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import time
import os


warnings.filterwarnings("ignore")


class MultiModalAudioProcessor:
    """
    多模态音频处理器：提供波形图、频谱图、梅尔频谱图、语谱图的统一预处理
    """
    def __init__(self, sample_rate=16000, n_fft=1024, hop_length=256, n_mels=128, device="cpu"):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.device = device
        
        # 初始化各种变换
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        ).to(device)
        
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            power=2.0
        ).to(device)
        
    def get_waveform(self, signal):
        """直接返回波形图数据"""
        return signal
    
    def get_spectrogram(self, signal):
        """获取频谱图特征"""
        return self.spectrogram(signal)
    
    def get_mel_spectrogram(self, signal):
        """获取梅尔频谱图特征"""
        return self.mel_spectrogram(signal)
    
    def get_speech_spectrogram(self, signal):
        """
        获取语谱图特征 (使用短时傅里叶变换并提取语音特征)
        """
        # 使用Python风格的API转换torch张量到numpy做处理
        signal_np = signal.cpu().numpy().squeeze()
        
        # 计算常规频谱图
        spec = librosa.stft(signal_np, n_fft=self.n_fft, hop_length=self.hop_length)
        
        # 提取相位信息和共振峰特征
        mag, phase = librosa.magphase(spec)
        
        # 转换回torch张量
        speech_spec = torch.from_numpy(np.abs(mag)).float().unsqueeze(0).to(self.device)
        return speech_spec
    
    def extract_all_features(self, signal):
        """提取所有模态特征"""
        return {
            'waveform': self.get_waveform(signal),
            'spectrogram': self.get_spectrogram(signal),
            'mel_spectrogram': self.get_mel_spectrogram(signal),
            'speech_spectrogram': self.get_speech_spectrogram(signal)
        }


class MultiModalAudioDataset(Dataset):
    """多模态音频数据集类"""
    def __init__(self,
                 annotations_file,
                 audio_dir,
                 processor,
                 target_sample_rate,
                 num_samples,
                 device,
                 modalities=None):
        """
        初始化多模态音频数据集
        
        参数:
            annotations_file: 标注文件路径
            audio_dir: 音频目录
            processor: 音频处理器
            target_sample_rate: 目标采样率
            num_samples: 采样点数量
            device: 计算设备
            modalities: 要使用的模态列表，默认全部使用
        """
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.device = device
        self.processor = processor
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples
        
        # 如果未指定模态，则使用所有模态
        if modalities is None:
            self.modalities = ['waveform', 'spectrogram', 'mel_spectrogram', 'speech_spectrogram']
        else:
            self.modalities = modalities

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        audio_sample_path = self._get_audio_sample_path(index)
        label = self._get_audio_sample_label(index)
        
        signal, sample_rate = torchaudio.load(audio_sample_path)
        signal = signal.to(self.device)
        
        # 数据预处理
        signal = self._resample_if_necessary(signal, sample_rate)
        signal = self._mix_down_if_necessary(signal)
        signal = self._cut_if_necessary(signal)
        signal = self._right_pad_if_necessary(signal)
        
        # 提取各模态特征
        features = {}
        if 'waveform' in self.modalities:
            features['waveform'] = self.processor.get_waveform(signal)
            
        if 'spectrogram' in self.modalities:
            spec = self.processor.get_spectrogram(signal)
            features['spectrogram'] = self._normalize_feature(spec)
            
        if 'mel_spectrogram' in self.modalities:
            mel_spec = self.processor.get_mel_spectrogram(signal)
            features['mel_spectrogram'] = self._normalize_feature(mel_spec)
            
        if 'speech_spectrogram' in self.modalities:
            speech_spec = self.processor.get_speech_spectrogram(signal)
            features['speech_spectrogram'] = self._normalize_feature(speech_spec)
        
        return features, label

    def _normalize_feature(self, feature):
        """对特征进行归一化处理"""
        is_zero = torch.all(feature == 0).item()
        if is_zero:
            return feature
        else:
            normalize = torchvision.transforms.Normalize(mean=feature.mean(), std=feature.std())
            return normalize(feature)

    def _cut_if_necessary(self, signal):
        if signal.shape[1] > self.num_samples:
            signal = signal[:, :self.num_samples]
        return signal

    def _right_pad_if_necessary(self, signal):
        length_signal = signal.shape[1]
        if length_signal < self.num_samples:
            num_missing_samples = self.num_samples - length_signal
            last_dim_padding = (0, num_missing_samples)
            signal = torch.nn.functional.pad(signal, last_dim_padding)
        return signal

    def _resample_if_necessary(self, signal, sr):
        if sr != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.target_sample_rate)
            signal = resampler(signal)
        return signal

    def _mix_down_if_necessary(self, signal):
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        return signal

    def _get_audio_sample_path(self, index):
        path = os.path.join(self.audio_dir, 'fold'+str(self.annotations.iloc[index, 5]),
                            self.annotations.iloc[
            index, 0]).replace("\\", "/")
        return path

    def _get_audio_sample_label(self, index):
        return self.annotations.iloc[index, 6]

class ResNetFeatureUnifier(nn.Module):
    """ResNet18特征形状统一化模块"""
    def __init__(self, target_shape=(4, 4), in_channels=512):
        super(ResNetFeatureUnifier, self).__init__()
        self.target_shape = target_shape
        self.in_channels = in_channels
        
        # 使用自适应池化统一空间尺寸
        self.adaptive_pool = nn.AdaptiveAvgPool2d(target_shape)
        
        # 形状统一后的特征处理
        self.post_process = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        
    def forward(self, x):
        """
        输入: [batch_size, 512, H, W] 形状的ResNet特征
        输出: [batch_size, 512, target_h, target_w] 形状的统一特征
        """
        # 统一空间尺寸
        x = self.adaptive_pool(x)
        
        # 后处理保持特征表达力
        x = self.post_process(x)
        
        return x

class AudioResNet18Module(nn.Module):
    """用于音频特征提取的ResNet18模块 - 增加形状统一化"""
    def __init__(self, in_channels, out_channels=256, input_is_1d=False, feature_shape=(4, 4)):
        super(AudioResNet18Module, self).__init__()
        
        # 原有代码保持不变
        self.input_is_1d = input_is_1d
        
        if input_is_1d:
            self.dim_transform = nn.Sequential(
                nn.AdaptiveAvgPool1d(256),
            )
        
        resnet = torchvision.models.resnet18(pretrained=True)
        
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # 修改这部分：添加特征形状统一化
        self.feature_unifier = ResNetFeatureUnifier(
            target_shape=feature_shape,
            in_channels=512  # ResNet18最后一层输出的通道数
        )
        
        # 全局池化和特征压缩（可选使用）
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, out_channels)
        
    def forward(self, x):
        # 1D到2D转换代码保持不变
        if self.input_is_1d:
            x = self.dim_transform(x)
            
            batch_size, channels, length = x.shape
            height = int(np.sqrt(length))
            width = length // height
            x = x[:, :, :height*width].view(batch_size, channels, height, width)
        
        # ResNet18前向传播
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 新增：特征形状统一化
        unified_features = self.feature_unifier(x)
        
        return unified_features
class ResNet1DBlock(nn.Module):
    """1D ResNet基本块，用于声波数据处理"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResNet1DBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out

class WaveformResNet18Module(nn.Module):
    """专门用于处理声波的1D ResNet18，然后将特征转换为2D"""
    def __init__(self, in_channels=256, out_channels=512, feature_shape=(4, 4)):
        super(WaveformResNet18Module, self).__init__()
        
        # 初始层 - 适当放大通道数来表示频率特征
        self.in_channels = 256  # 修改为与输入张量的通道数一致
        self.conv1 = nn.Conv1d(in_channels, self.in_channels, kernel_size=7, 
                              stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # 四个层级，结构类似2D ResNet18
        self.layer1 = self._make_layer(256, 2, stride=1)  # 修改通道数为 256
        self.layer2 = self._make_layer(128, 2, stride=2)  # 修改通道数为 128
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        
        # 用于调整特征长度的自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool1d(feature_shape[0] * feature_shape[1])
        
        # 将1D特征重塑为2D的转换层
        self.to_2d_conv = nn.Conv1d(512, out_channels, kernel_size=1)
        self.to_2d_bn = nn.BatchNorm1d(out_channels)
        
        # 记录目标特征形状
        self.feature_shape = feature_shape
        
        # 可选：添加通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_channels, out_channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels // 16, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
    def _make_layer(self, channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm1d(channels)
            )
            
        layers = []
        layers.append(ResNet1DBlock(self.in_channels, channels, stride, downsample))
        self.in_channels = channels
        for _ in range(1, blocks):
            layers.append(ResNet1DBlock(self.in_channels, channels))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        输入: [batch_size, channels, time_steps]
        输出: [batch_size, out_channels, height, width]
        """
        # 初始层处理
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 残差块处理
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # [B, 512, time]
        
        # 调整特征长度
        x = self.adaptive_pool(x)  # [B, 512, h*w]
        
        # 通道调整
        x = self.to_2d_conv(x)  # [B, out_channels, h*w]
        x = self.to_2d_bn(x)
        x = self.relu(x)
        
        # 可选：添加通道注意力
        attention = self.channel_attention(x)
        x = x * attention
        
        # 将1D特征重塑为2D
        batch_size, channels, length = x.shape
        height, width = self.feature_shape
        
        # 确保长度与所需的高*宽匹配
        if length != height * width:
            x = nn.functional.adaptive_avg_pool1d(x, height * width)
            
        # 重塑为 [batch_size, channels, height, width]
        x = x.view(batch_size, channels, height, width)
        
        return x
class WaveformFeatureExtractor(nn.Module):
    """波形图特征提取器 - 添加ResNet18深度特征提取"""
    def __init__(self, in_channels=1, hidden_dim=64):
        super(WaveformFeatureExtractor, self).__init__()
        
        # 原有的特征提取层
        self.conv1d_1 = nn.Conv1d(in_channels, hidden_dim, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        # 第二层卷积（添加残差连接）
        self.conv1d_2 = nn.Conv1d(hidden_dim, hidden_dim*2, kernel_size=5, stride=2, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden_dim*2)
        self.res_conv1 = nn.Conv1d(hidden_dim, hidden_dim*2, kernel_size=1, stride=2)  # 用于维度匹配的残差连接
        
        # 第三层卷积
        self.conv1d_3 = nn.Conv1d(hidden_dim*2, hidden_dim*4, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_dim*4)
        
        self.pool = nn.MaxPool1d(4, stride=2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # 注意力机制增强时域特征
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim*4, hidden_dim*4),
            nn.Sigmoid()
        )
        
        # # 新增：ResNet18深度特征提取模块
        # self.resnet_module = AudioResNet18Module(
        #     in_channels=hidden_dim*4,  # 输入是前面卷积层的输出通道数
        #     out_channels=256,          # 统一输出特征维度为256
        #     input_is_1d=True           # 波形图是1D输入
        # )
                # 添加1D ResNet18深度特征提取
        # 添加1D ResNet18深度特征提取，调整输入通道为256
        self.resnet_1d = WaveformResNet18Module(
            in_channels=256,            # 直接处理输入的256通道
            out_channels=512,           # 输出512通道的特征
            feature_shape=(4, 4)        # 输出4x4的特征图
        )
        
    def forward(self, x):
        # 原有的特征提取流程
        x = self.relu(self.bn1(self.conv1d_1(x)))
        x = self.pool(x)
        
        # # 添加残差连接
        # residual = self.res_conv1(x)
        x = self.relu(self.bn2(self.conv1d_2(x)))
        # x = x + residual
        
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv1d_3(x)))
        x = self.pool(x)
        
        # # 时间注意力机制
        # b, c, t = x.size()
        # global_avg = torch.mean(x, dim=2, keepdim=True)
        # attention_weights = self.attention(global_avg.squeeze(2))
        # attention_weights = attention_weights.unsqueeze(2)
        # x = x * attention_weights
        
        # # 新增：通过ResNet18提取深度特征
        # deep_features = self.resnet_module(x)
        # 使用专用1D ResNet18处理波形数据，并转为2D表示
        deep_features = self.resnet_1d(x)
        
        return deep_features, x  # 返回深度特征和中间特征


class SpectrogramFeatureExtractor(nn.Module):
    """频谱图特征提取器 - 添加ResNet18深度特征提取"""
    def __init__(self, in_channels=1, hidden_dim=64):
        super(SpectrogramFeatureExtractor, self).__init__()
        
        # 原有的特征提取层
        self.conv2d_1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        
        # 第二层卷积（添加残差连接）
        self.conv2d_2 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(hidden_dim*2)
        self.res_conv1 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=1, stride=2)
        
        # 第三层卷积
        self.conv2d_3 = nn.Conv2d(hidden_dim*2, hidden_dim*4, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_dim*4)
        
        self.pool = nn.MaxPool2d(2, stride=2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # 频域注意力机制
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim*4, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim*4, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 新增：ResNet18深度特征提取模块
        self.resnet_module = AudioResNet18Module(
            in_channels=hidden_dim*4,  # 输入是前面卷积层的输出通道数
            out_channels=256,          # 统一输出特征维度为256
            input_is_1d=False          # 频谱图是2D输入
        )
        
    def forward(self, x):
        # 原有的特征提取流程
        x = self.relu(self.bn1(self.conv2d_1(x)))
        x = self.pool(x)
        
        # # 添加残差连接
        # residual = self.res_conv1(x)
        x = self.relu(self.bn2(self.conv2d_2(x)))
        # x = x + residual
        
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv2d_3(x)))
        
        # # 通道注意力
        # att = self.channel_attention(x)
        # x = x * att
        
        # 新增：通过ResNet18提取深度特征
        deep_features = self.resnet_module(x)
        
        return deep_features, x  # 返回深度特征和中间特征


class MelSpectrogramFeatureExtractor(nn.Module):
    """梅尔频谱图特征提取器 - 添加ResNet18深度特征提取"""
    def __init__(self, in_channels=1, hidden_dim=64):
        super(MelSpectrogramFeatureExtractor, self).__init__()
        
        # 原有的特征提取层
        self.conv2d_1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=(7, 3), stride=2, padding=(3, 1))
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        
        # 第二层卷积（添加残差连接）
        self.conv2d_2 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=(5, 3), stride=2, padding=(2, 1))
        self.bn2 = nn.BatchNorm2d(hidden_dim*2)
        self.res_conv1 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=1, stride=2)
        
        # 第三层卷积
        self.conv2d_3 = nn.Conv2d(hidden_dim*2, hidden_dim*4, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_dim*4)
        
        self.pool = nn.MaxPool2d(2, stride=2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # 空间注意力机制
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # 新增：ResNet18深度特征提取模块
        self.resnet_module = AudioResNet18Module(
            in_channels=hidden_dim*4,  # 输入是前面卷积层的输出通道数
            out_channels=256,          # 统一输出特征维度为256
            input_is_1d=False          # 梅尔频谱图是2D输入
        )
        
    def forward(self, x):
        # 原有的特征提取流程
        x = self.relu(self.bn1(self.conv2d_1(x)))
        x = self.pool(x)
        
        # # 添加残差连接
        # residual = self.res_conv1(x)
        x = self.relu(self.bn2(self.conv2d_2(x)))
        # x = x + residual
        
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv2d_3(x)))
        
        # # 空间注意力
        # avg_pool = torch.mean(x, dim=1, keepdim=True)
        # max_pool, _ = torch.max(x, dim=1, keepdim=True)
        # spatial_features = torch.cat([avg_pool, max_pool], dim=1)
        # spatial_att = self.spatial_attention(spatial_features)
        # x = x * spatial_att
        
        # 新增：通过ResNet18提取深度特征
        deep_features = self.resnet_module(x)
        
        return deep_features, x  # 返回深度特征和中间特征


class SpeechSpectrogramFeatureExtractor(nn.Module):
    """语谱图特征提取器 - 添加ResNet18深度特征提取"""
    def __init__(self, in_channels=1, hidden_dim=64):
        super(SpeechSpectrogramFeatureExtractor, self).__init__()
        
        # 原有的特征提取层
        self.conv2d_1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        
        # 第二层卷积（添加残差连接）
        self.conv2d_2 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2))
        self.bn2 = nn.BatchNorm2d(hidden_dim*2)
        self.res_conv1 = nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=1, stride=(2, 1))
        
        # 第三层卷积
        self.conv2d_3 = nn.Conv2d(hidden_dim*2, hidden_dim*4, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_dim*4)
        
        self.pool = nn.MaxPool2d((2, 2), stride=(2, 2))
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
        # 混合注意力机制
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim*4, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim*4, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=(1, 7), padding=(0, 3)),
            nn.Sigmoid()
        )
        
        # 新增：ResNet18深度特征提取模块
        self.resnet_module = AudioResNet18Module(
            in_channels=hidden_dim*4,  # 输入是前面卷积层的输出通道数
            out_channels=256,          # 统一输出特征维度为256
            input_is_1d=False          # 语谱图是2D输入
        )
        
    def forward(self, x):
        # 原有的特征提取流程
        x = self.relu(self.bn1(self.conv2d_1(x)))
        x = self.pool(x)
        
        # # 添加残差连接
        # residual = self.res_conv1(x)
        x = self.relu(self.bn2(self.conv2d_2(x)))
        # x = x + residual
        
        x = self.pool(x)
        x = self.relu(self.bn3(self.conv2d_3(x)))
        
        # # 混合注意力
        # channel_att = self.channel_att(x)
        # x = x * channel_att
        #
        # avg_pool = torch.mean(x, dim=1, keepdim=True)
        # max_pool, _ = torch.max(x, dim=1, keepdim=True)
        # spatial_features = torch.cat([avg_pool, max_pool], dim=1)
        # spatial_att = self.spatial_att(spatial_features)
        # x = x * spatial_att
        
        # 新增：通过ResNet18提取深度特征
        deep_features = self.resnet_module(x)
        
        return deep_features, x  # 返回深度特征和中间特征

class UnifiedFeatureProcessor(nn.Module):
    """特征尺寸统一化处理器"""
    def __init__(self, target_shape=(128, 128), hidden_dim=64):
        super(UnifiedFeatureProcessor, self).__init__()
        
        # 处理波形图 (1D → 2D)
        self.waveform_processor = nn.Sequential(
            # 将一维波形图重组为二维表示
            # 使用1D卷积调整通道维度，然后重塑
            nn.Conv1d(hidden_dim*4, target_shape[0], kernel_size=1),
            nn.BatchNorm1d(target_shape[0]),
            nn.ReLU(),
            # Reshape操作在forward中实现
        )
        
        # 处理2D频谱特征 (任意尺寸 → 目标尺寸)
        self.spectrogram_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d(target_shape),
            nn.BatchNorm2d(hidden_dim*4),
        )
        
    def forward_waveform(self, x, target_shape):
        """处理波形特征到统一尺寸"""
        # x形状: [batch_size, channels, time]
        batch_size, channels = x.shape[0], x.shape[1]
        
        # 调整通道数，获得新的通道表示
        x = self.waveform_processor(x)  # [batch, target_shape[0], time]
        
        # 使用自适应池化调整时间维度
        x = nn.functional.adaptive_avg_pool1d(x, target_shape[1])  # [batch, target_shape[0], target_shape[1]]
        
        # 重塑为2D特征图
        return x.reshape(batch_size, 1, target_shape[0], target_shape[1])
    
    def forward_spectrogram(self, x):
        """处理频谱特征到统一尺寸"""
        # 直接使用自适应池化调整尺寸
        x = self.spectrogram_processor(x)
        return x

class CBAM(nn.Module):
    """CBAM: Convolutional Block Attention Module"""
    def __init__(self, channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        
        # 通道注意力模块
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction_ratio, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # 空间注意力模块
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_attention(x)
        x = x * channel_att
        
        # 空间注意力
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = self.spatial_attention(torch.cat([avg_pool, max_pool], dim=1))
        x = x * spatial_att
        
        return x
class EnhancedMultiModalFusionModelWithAttention(nn.Module):
    """带有通道注意力机制和可调整人工权重的多模态融合模型"""
    def __init__(self, num_classes=10, hidden_dim=64, feature_shape=(4, 4)):
        super(EnhancedMultiModalFusionModelWithAttention, self).__init__()
        
        # 特征提取器配置
        self.waveform_extractor = WaveformFeatureExtractor(hidden_dim=hidden_dim)
        self.spectrogram_extractor = SpectrogramFeatureExtractor(hidden_dim=hidden_dim)
        self.mel_spectrogram_extractor = MelSpectrogramFeatureExtractor(hidden_dim=hidden_dim)
        # self.speech_spectrogram_extractor = SpeechSpectrogramFeatureExtractor(hidden_dim=hidden_dim)
        
        self.feature_shape = feature_shape
        
        # 全局池化层
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
                
        # CBAM 注意力模块
        self.cbam = CBAM(channels=512 * 3)  # 拼接后的通道数为 512 * 3
        
        # 通道注意力机制 - 为512*3个通道分配权重
        self.channel_attention = nn.Sequential(
            nn.Linear(512*3, 128),  # 降维
            nn.ReLU(),
            nn.Linear(128, 512*3),  # 升维回原始通道数
            nn.Sigmoid()           # 输出0-1之间的权重
        )
        
        # 特征融合 - 使用全连接层处理展平的特征图
        self.fusion = nn.Sequential(
            nn.Flatten(),  # 将 [B, 512*3, 4, 4] 展平为 [B, 512*3*4*4]
            nn.Linear(512*3*4*4, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU()
        )
        
        # 分类器
        self.classifier = nn.Linear(512, num_classes)
        
        # 添加可手动设置的模态权重系数 - 默认都设为1.0
        self.manual_weight_waveform = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.manual_weight_spectrogram = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.manual_weight_mel = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        # self.manual_weight_speech = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        
    def set_manual_weights(self, waveform_weight=1.0, spectrogram_weight=1.0, 
                          mel_weight=1.0, speech_weight=1.0):
        """设置人工权重系数"""
        self.manual_weight_waveform.data = torch.tensor(waveform_weight)
        self.manual_weight_spectrogram.data = torch.tensor(spectrogram_weight)
        self.manual_weight_mel.data = torch.tensor(mel_weight)
        # self.manual_weight_speech.data = torch.tensor(speech_weight)
        
    def forward(self, inputs):
        """前向传播"""
        # 提取各模态特征
        waveform_deep_features, _ = None, None
        spectrogram_deep_features, _ = None, None
        mel_deep_features, _ = None, None
        # speech_deep_features, _ = None, None
        
        if 'waveform' in inputs:
            waveform_deep_features, _ = self.waveform_extractor(inputs['waveform'])
            
        if 'spectrogram' in inputs:
            spectrogram_deep_features, _ = self.spectrogram_extractor(inputs['spectrogram'])
            
        if 'mel_spectrogram' in inputs:
            mel_deep_features, _ = self.mel_spectrogram_extractor(inputs['mel_spectrogram'])
            
        # if 'speech_spectrogram' in inputs:
        #     speech_deep_features, _ = self.speech_spectrogram_extractor(inputs['speech_spectrogram'])
        
        # 处理缺失模态
        device = next(iter(inputs.values())).device
        batch_size = next(iter(inputs.values())).shape[0]
        
        # 为缺失的模态创建零张量
        if waveform_deep_features is None:
            waveform_deep_features = torch.zeros(batch_size, 512, 
                                              self.feature_shape[0], 
                                              self.feature_shape[1]).to(device)
        if spectrogram_deep_features is None:
            spectrogram_deep_features = torch.zeros_like(waveform_deep_features).to(device)
        if mel_deep_features is None:
            mel_deep_features = torch.zeros_like(waveform_deep_features).to(device)
        # if speech_deep_features is None:
        #     speech_deep_features = torch.zeros_like(waveform_deep_features).to(device)
        
        # 全局池化 - 将特征图从[B, 512, 4, 4]压缩到[B, 512]
        # waveform_pooled = self.global_pool(waveform_deep_features).view(batch_size, -1)
        # spectrogram_pooled = self.global_pool(spectrogram_deep_features).view(batch_size, -1)
        # mel_pooled = self.global_pool(mel_deep_features).view(batch_size, -1)
        # speech_pooled = self.global_pool(speech_deep_features).view(batch_size, -1)
        
        # 拼接所有模态特征
        concat_features = torch.cat([
            waveform_deep_features,
            spectrogram_deep_features,
            mel_deep_features
            # speech_pooled
        ], dim=1)  # [B, 512*3]
        
        # 应用 CBAM 注意力模块
        attention_features = self.cbam(concat_features)  # [B, 512*3, 4, 4]
        
        # 拆分注意力特征
        waveform_attention = attention_features[:, :512, :, :]
        spectrogram_attention = attention_features[:, 512:1024, :, :]
        mel_attention = attention_features[:, 1024:1536, :, :]
        
        # 应用手动权重系数
        waveform_attention = waveform_attention * self.manual_weight_waveform
        spectrogram_attention = spectrogram_attention * self.manual_weight_spectrogram
        mel_attention = mel_attention * self.manual_weight_mel
        
        # 对每个模态特征应用权重
        weighted_waveform = waveform_deep_features * waveform_attention
        weighted_spectrogram = spectrogram_deep_features * spectrogram_attention
        weighted_mel = mel_deep_features * mel_attention
        
        # 重新拼接加权后的特征
        weighted_features = torch.cat([
            weighted_waveform,
            weighted_spectrogram,
            weighted_mel
        ], dim=1)  # [B, 512*3, 4, 4]
        
        # 特征融合
        fused_features = self.fusion(weighted_features)  # [B, 512]
        
        # 分类
        logits = self.classifier(fused_features)
        
        return logits

def prepare_multimodal_dataloaders(annotations_file, audio_dir, sample_rate, num_samples, batch_size, seed, n_fft,
                                  hop_length, n_mels, train_ratio=0.8, modalities=None, device="cpu"):
    """准备多模态数据加载器"""
    torch.manual_seed(seed)
    
    # 创建音频处理器
    processor = MultiModalAudioProcessor(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        device=device
    )
    
    # 创建数据集
    dataset = MultiModalAudioDataset(
        annotations_file=annotations_file,
        audio_dir=audio_dir,
        processor=processor,
        target_sample_rate=sample_rate,
        num_samples=num_samples,
        device=device,
        modalities=modalities
    )
    
    # 划分训练集和测试集
    train_size = int(train_ratio * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    print("数据总数：", train_dataset.__len__() + test_dataset.__len__())
    print("训练数据数：", train_dataset.__len__())
    print("测试数据数：", test_dataset.__len__())
    
    # 定义数据加载器
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataloader, test_dataloader


# 返回类别和类别对应的值
def get_class_mapping(file_path):
    value_label_class = dict()
    annotations = pd.read_csv(file_path)
    for index, row in annotations.iterrows():
        value_label_class[row[6]] = row[7]
    return value_label_class


def save_folder_path(folder_path):
    """检查默认文件夹是否存在，如果不存在则创建"""
    file_number = 1
    flie_path = folder_path
    while os.path.exists(flie_path):
        flie_path = f"{folder_path}_{file_number}"
        file_number += 1

    if not os.path.exists(flie_path):
        os.makedirs(flie_path)
    new_file_path = flie_path
    return new_file_path

def eval_model(model, eval_dataloader, device, loss_fn):
    """评估模型性能"""
    preds = []
    predsx = []
    actuals = []
    sources = []
    
    # 在测试集上进行评估
    model.eval()
    with torch.no_grad():
        eval_total_loss = 0.0
        eval_total_samples = 0
        for features, labels in eval_dataloader:
            # 将输入数据和标签移动到设备上
            for modality in features:
                features[modality] = features[modality].to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(features)

            # 计算预测结果
            predictions = torch.argmax(outputs, dim=1)

            # 记录预测索引
            predicted_index = outputs.argmax(1)
            predsx.append(predicted_index.tolist())

            # 将预测结果和标签保存到列表中
            preds.extend(predictions.tolist())
            actuals.extend(labels.tolist())

            # 获取预测的类别名称(如果有类别映射)
            try:
                sources.append([value_label_class[p] for p in predictions.tolist()])
            except:
                sources.append(predictions.tolist())

            # 计算损失值
            loss = loss_fn(outputs, labels)
            eval_total_loss += loss.item() * labels.size(0)
            eval_total_samples += labels.size(0)
            
        losses = eval_total_loss / eval_total_samples
    
    return preds, actuals, sources, losses, predsx

if __name__ == "__main__":
    # 训练配置参数
    EVAL_LAST_MODEL = True  # 是否评估最后一轮模型
    EVAL_BEST_MODEL = True  # 是否评估最好的模型
    EPOCHS = 300             # 训练轮数
    batch_size = 32         # 批次大小
    LEARNING_RATE = 0.001   # 学习率
    
    # 保存文件夹名称
    save_path_name = '420multimodal_audio_fusion_model_u8k'

    # 迁移学习预训练模型参数
    pre_m_flag = False      # 是否使用预训练模型
    pre_model_path = "./model/pretrained_model.pth"

    # 检测是否有可用的GPU，有则使用，否则使用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运算方式： {device}")
    
    # 数据参数设置
    ANNOTATIONS_FILE = "./UrbanSound8K/metadata/UrbanSound8K.csv"
    AUDIO_DIR = "./UrbanSound8K/audio"
    NUM_SAMPLES = 80000  # 每个样本总采样数
    SAMPLE_RATE = 16000  # 采样率

    seed = 123          # 设置随机种子
    train_ratio = 0.8   # 训练集占总数据集比例
    N_FFT = 1024        # FFT窗口大小
    HOP_LENGTH = 256    # 滑动窗口大小
    N_MELS = 128        # 梅尔频谱图的高度
    
    # 使用的模态
    modalities = ['waveform', 'spectrogram', 'mel_spectrogram']

    # 训练集保存路径
    TRAIN_FILE_PATH = f"./runs/{save_path_name}/train/"
    TRAIN_FILE_PATH = save_folder_path(TRAIN_FILE_PATH)
    
    # 评估集保存路径
    EVAL_FILE_PATH = f"./runs/{save_path_name}/eval/"
    EVAL_FILE_PATH = save_folder_path(EVAL_FILE_PATH)
    
    # 训练模型保存路径
    MODEL_WEIGHT_NAME = "model_last.pth"
    BEST_MODEL_WEIGHT_NAME = "model_best.pth"
    
    # 临时权重保存路径
    temp_weight_path = os.path.join(TRAIN_FILE_PATH, MODEL_WEIGHT_NAME)
    temp_best_weight_path = os.path.join(TRAIN_FILE_PATH, BEST_MODEL_WEIGHT_NAME)

    # 获取类别映射
    value_label_class = get_class_mapping(ANNOTATIONS_FILE)
    print("类别数：", len(value_label_class))
    
    # 准备数据加载器
    train_dataloader, eval_dataloader = prepare_multimodal_dataloaders(
        ANNOTATIONS_FILE, AUDIO_DIR, SAMPLE_RATE, NUM_SAMPLES, 
        batch_size, seed, N_FFT, HOP_LENGTH, N_MELS, 
        train_ratio=train_ratio, modalities=modalities, device="cpu"
    )

    # 创建模型、损失函数和优化器
    model = EnhancedMultiModalFusionModelWithAttention(num_classes=len(value_label_class)).to(device)
    
    # 手动设置模态权重（可选）
    model.set_manual_weights(
        waveform_weight=1.2,     # 增强波形特征的重要性
        spectrogram_weight=1.1,  # 轻微增强频谱图特征
        mel_weight=1.0           # 保持默认权重
    )
    
    # 加载预训练模型
    if pre_m_flag:
        model.load_state_dict(torch.load(pre_model_path))

    # 定义损失函数和优化器
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ---------------------------------------------------训练过程-----------------------------------------------------------
    # 初始化早停参数
    best_val_loss = float('inf')  # 最好的测试集loss
    best_val_acc = 0.0            # 最好的测试集准确率
    patience = 10                 # 早停耐心值
    counter = 0                   # 早停计数器

    # 记录训练过程中的指标
    start_time_sum = time.time()
    train_loss_Data = []  # 记录每个epoch的训练集loss
    eval_loss_Data = []   # 记录每个epoch的测试集loss
    eval_acc_Data = []    # 记录每个epoch的测试集准确率

    # 开始训练循环
    for i in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_samples = 0
        print("------------------------------------------------------")
        print(f"----->Epoch {i + 1}<-----")
        
        # 计时
        start_time_one_epoch = time.time()
        
        # 训练一个epoch
        for features, labels in train_dataloader:
            optimizer.zero_grad()
            
            # 将特征和标签移至设备
            for modality in features:
                features[modality] = features[modality].to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(features)
            
            # 计算损失
            loss = loss_fn(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
        # 计算本轮训练的平均损失
        epoch_train_loss = total_loss / total_samples
        train_loss_Data.append(epoch_train_loss)
        
        end_time_one_epoch = time.time()
        print(f"Epoch {i + 1}轮训练的loss: {epoch_train_loss:.4f}")
        print(f"Epoch {i + 1}轮模型花费时间: {(end_time_one_epoch - start_time_one_epoch):.2f} s")
        
        # 在验证集上评估模型
        print(f"--Epoch {i + 1}评测--")
        all_predictions = []
        all_labels = []
        
        model.eval()
        with torch.no_grad():
            eval_total_loss = 0.0
            eval_total_samples = 0
            
            for features, labels in eval_dataloader:
                # 将特征和标签移至设备
                for modality in features:
                    features[modality] = features[modality].to(device)
                labels = labels.to(device)
                
                # 前向传播
                outputs = model(features)
                
                # 计算预测结果
                predictions = torch.argmax(outputs, dim=1)
                
                # 保存预测和标签
                all_predictions.extend(predictions.tolist())
                all_labels.extend(labels.tolist())
                
                # 计算损失
                loss = loss_fn(outputs, labels)
                eval_total_loss += loss.item() * labels.size(0)
                eval_total_samples += labels.size(0)
                
            # 计算验证集平均损失
            eval_val_loss = eval_total_loss / eval_total_samples
            eval_loss_Data.append(eval_val_loss)
            print(f"Epoch {i + 1}轮评估的loss: {eval_val_loss:.4f}")
            
            # 计算评估指标
            accuracy = accuracy_score(all_labels, all_predictions)
            eval_acc_Data.append(accuracy)
            
            # 计算其他评估指标
            precision = precision_score(all_labels, all_predictions, average='macro')
            recall = recall_score(all_labels, all_predictions, average='macro')
            f1 = f1_score(all_labels, all_predictions, average='macro')
            
            print(f"Epoch {i + 1}轮评估的准确率: {accuracy:.4f}")
            print(f"精确率: {precision:.4f}")
            print(f"召回率: {recall:.4f}")
            print(f"F1值: {f1:.4f}")
            
            # 保存最佳模型
            if accuracy > best_val_acc:
                print(f"Epoch {i + 1}轮评估的准确率: {accuracy:.4f}，比上一轮的准确率: {best_val_acc:.4f}大，保存模型权重")
                best_val_acc = accuracy
                torch.save(model.state_dict(), temp_best_weight_path)
                counter = 0
            else:
                counter += 1
                
            # 早停检查
            if counter >= patience:
                print("训练早停")
                #break
                
            print(f"当前最佳准确率: {best_val_acc:.4f}")
            
    # 保存最终模型
    torch.save(model.state_dict(), temp_weight_path)
    print(f"训练最后的模型权重保存路径： {temp_weight_path}")
    
    # 计算总训练时间
    end_time_sum = time.time()
    print(f"训练模型总花费时间：{end_time_sum - start_time_sum:.2f}秒")
    print("完成训练。")

    # ---------------------------------------------------可视化训练过程-----------------------------------------------------------
    # 绘制训练集loss
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 24})
    plt.plot(train_loss_Data)
    plt.title('Training Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['train'], loc='upper right')
    temp_loss_path = os.path.join(TRAIN_FILE_PATH, 'train_loss.png')
    plt.savefig(temp_loss_path)
    print(f"训练集loss保存路径： {temp_loss_path}")

    # 绘制评估集loss
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 24})
    plt.plot(eval_loss_Data)
    plt.title('Validation Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['validation'], loc='upper right')
    temp_loss_path = os.path.join(TRAIN_FILE_PATH, 'eval_loss.png')
    plt.savefig(temp_loss_path)

    # 绘制评估集accuracy
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 24})
    plt.plot(eval_acc_Data)
    plt.title('Validation Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['validation'], loc='lower right')
    temp_acc_path = os.path.join(TRAIN_FILE_PATH, 'eval_acc.png')
    plt.savefig(temp_acc_path)
    print(f"评估集accuracy保存路径： {temp_acc_path}")

    # ---------------------------------------------------模型评估-----------------------------------------------------------
    # 评估最后一轮模型
    if EVAL_LAST_MODEL:
        print("-------------------评估最后一轮模型-------------------")
        # 加载最后一轮模型
        model.load_state_dict(torch.load(temp_weight_path))
        predicted_labels, actual_labels, sources, losses, predsx = eval_model(model, eval_dataloader, device, loss_fn)
        
        # 打印预测结果和实际标签
        print(f"predicted_labels: '{predicted_labels}'\n, actual_labels: '{actual_labels}'\n, sources: '{sources}'")
        
        # 计算各项评估指标
        accuracy = accuracy_score(actual_labels, predicted_labels)
        precision = precision_score(actual_labels, predicted_labels, average='macro')
        recall = recall_score(actual_labels, predicted_labels, average='macro')
        f1 = f1_score(actual_labels, predicted_labels, average='macro')
        
        print("准确率:", accuracy)
        print("精确率:", precision)
        print("召回率:", recall)
        print("F1 值:", f1)
        
        # 输出分类报告
        report = classification_report(actual_labels, predicted_labels)
        report_data = precision_recall_fscore_support(actual_labels, predicted_labels, average='macro')
        print(f"分类报告：\n", report)
        print(f"分类报告数据：\n", report_data)
        
        # 解析分类报告
        lines = report.split('\n')
        class_names = []
        metrics = ['precision', 'recall', 'f1-score', 'support']
        data = {}
        
        for i, line in enumerate(lines[2:-5]):
            row = line.split()
            # 使用数字索引获取类别名称
            class_name = value_label_class[i]
            class_names.append(class_name)
            scores = [float(x) for x in row[1:4]]
            support = int(float(row[4]))  # 先转为浮点数再转为整数
            data[class_name] = dict(zip(metrics, scores + [support]))
        
        # 提取指标数据
        precision_values = [data[class_name]['precision'] for class_name in class_names]
        recall_values = [data[class_name]['recall'] for class_name in class_names]
        f1_score_values = [data[class_name]['f1-score'] for class_name in class_names]
        
        # 绘制分类报告柱状图
        x = range(len(class_names))
        plt.figure(figsize=(15, 10), dpi=600)
        plt.rcParams.update({'font.size': 18})
        plt.bar([i-0.2 for i in x], precision_values, width=0.2, label='Precision')
        plt.bar([i for i in x], recall_values, width=0.2, label='Recall')
        plt.bar([i+0.2 for i in x], f1_score_values, width=0.2, label='F1-score')
        plt.xticks(x, class_names)
        plt.xlabel('Class')
        plt.ylabel('Score')
        plt.title('Classification Report')
        plt.legend()
        temp_histogram_path = os.path.join(EVAL_FILE_PATH, 'end_histogram.png')
        plt.savefig(temp_histogram_path)
        
        # 计算并绘制混淆矩阵
        cm = confusion_matrix(actual_labels, predicted_labels)
        plt.figure(figsize=(15, 10), dpi=600)
        plt.rcParams.update({'font.size': 18})
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        # 设置坐标轴刻度
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names)
        plt.yticks(tick_marks, class_names)
        
        # 在每个格子中显示数值
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")
        
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        temp_confusion_path = os.path.join(EVAL_FILE_PATH, 'end_confusion.png')
        plt.savefig(temp_confusion_path)
        
        # 保存评估结果到文件
        value_file_path = os.path.join(EVAL_FILE_PATH, 'end_value.txt')
        with open(value_file_path, "w", encoding="utf-8") as file:
            file.write(f"predicted_labels: '{predicted_labels}'\n, actual_labels: '{actual_labels}'\n, sources: '{sources}\n'")
            file.write(f"数据: '{data}'\n")
            file.write(f"准确率: '{accuracy}'\n")
            file.write(f"精确率: '{precision}'\n")
            file.write(f"召回率: '{recall}'\n")
            file.write(f"F1 值: '{f1}'\n")
            file.write(f"类别数: '{len(value_label_class)}'\n")
            file.write(f"分类报告: '{report}'\n")
            file.write(f"分类报告数据: '{report_data}'\n")
    
    # 评估最佳模型
    if EVAL_BEST_MODEL:
        print("-------------------评估最佳模型-------------------")
        # 加载最佳模型
        model.load_state_dict(torch.load(temp_best_weight_path))
        predicted_labels, actual_labels, sources, losses, predsx = eval_model(model, eval_dataloader, device, loss_fn)
        
        # 打印预测结果和实际标签
        print(f"predicted_labels: '{predicted_labels}'\n, actual_labels: '{actual_labels}'\n, sources: '{sources}'")
        
        # 计算各项评估指标
        accuracy = accuracy_score(actual_labels, predicted_labels)
        precision = precision_score(actual_labels, predicted_labels, average='macro')
        recall = recall_score(actual_labels, predicted_labels, average='macro')
        f1 = f1_score(actual_labels, predicted_labels, average='macro')
        
        print("准确率:", accuracy)
        print("精确率:", precision)
        print("召回率:", recall)
        print("F1 值:", f1)
        
        # 输出分类报告
        report = classification_report(actual_labels, predicted_labels)
        report_data = precision_recall_fscore_support(actual_labels, predicted_labels, average='macro')
        print(f"分类报告：\n", report)
        print(f"分类报告数据：\n", report_data)
        
        # 解析分类报告
        lines = report.split('\n')
        class_names = []
        metrics = ['precision', 'recall', 'f1-score', 'support']
        data = {}
        
        for i, line in enumerate(lines[2:-5]):
            row = line.split()
            class_name = value_label_class[i]
            class_names.append(class_name)
            scores = [float(x) for x in row[1:4]]
            support = int(float(row[4]))  # 先转为浮点数再转为整数
            data[class_name] = dict(zip(metrics, scores + [support]))
        
        # 提取指标数据
        precision_values = [data[class_name]['precision'] for class_name in class_names]
        recall_values = [data[class_name]['recall'] for class_name in class_names]
        f1_score_values = [data[class_name]['f1-score'] for class_name in class_names]
        
        # 绘制分类报告柱状图
        x = range(len(class_names))
        plt.figure(figsize=(15, 10), dpi=600)
        plt.rcParams.update({'font.size': 18})
        plt.bar([i-0.2 for i in x], precision_values, width=0.2, label='Precision')
        plt.bar([i for i in x], recall_values, width=0.2, label='Recall')
        plt.bar([i+0.2 for i in x], f1_score_values, width=0.2, label='F1-score')
        plt.xticks(x, class_names)
        plt.xlabel('Class')
        plt.ylabel('Score')
        plt.title('Classification Report')
        plt.legend()
        temp_histogram_path = os.path.join(EVAL_FILE_PATH, 'best_histogram.png')
        plt.savefig(temp_histogram_path)
        
        # 计算并绘制混淆矩阵
        cm = confusion_matrix(actual_labels, predicted_labels)
        plt.figure(figsize=(15, 10), dpi=600)
        plt.rcParams.update({'font.size': 18})
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        # 设置坐标轴刻度
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names)
        plt.yticks(tick_marks, class_names)
        
        # 在每个格子中显示数值
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")
        
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        temp_confusion_path = os.path.join(EVAL_FILE_PATH, 'best_confusion.png')
        plt.savefig(temp_confusion_path)
        
        # 保存评估结果到文件
        value_file_path = os.path.join(EVAL_FILE_PATH, 'best_value.txt')
        with open(value_file_path, "w", encoding="utf-8") as file:
            file.write(f"predicted_labels: '{predicted_labels}'\n, actual_labels: '{actual_labels}'\n, sources: '{sources}\n'")
            file.write(f"数据: '{data}'\n")
            file.write(f"准确率: '{accuracy}'\n")
            file.write(f"精确率: '{precision}'\n")
            file.write(f"召回率: '{recall}'\n")
            file.write(f"F1 值: '{f1}'\n")
            file.write(f"类别数: '{len(value_label_class)}'\n")
            file.write(f"分类报告: '{report}'\n")
            file.write(f"分类报告数据: '{report_data}'\n")