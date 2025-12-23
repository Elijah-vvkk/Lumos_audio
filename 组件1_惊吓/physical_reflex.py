from collections import deque

import numpy as np


class PhysicalReflexEngine:
    """
    组件一：物理反射模块（Physical Reflex Engine）
    ------------------------------------------------
    【模块职责】
    - 仅基于音频的物理特征（能量/RMS），在“不说话”时快速识别“惊吓”事件；
    - 通过短时能量 / 长时能量 (STA/LTA) 比值，检测拍桌子、关门声等瞬时大脉冲；
    - 不依赖任何深度学习模型，全部基于 numpy 数学运算，延迟极低。

    【当前状态】
    - 本文件是一个“实验用组件库”，供后续单独迭代；
    - 主程序 streaming.py 已回退为仅做 VAD，暂不直接引用本模块。
    """

    def __init__(self, sample_rate: int = 16000, chunk_size: int = 512) -> None:
        """
        初始化物理反射引擎。

        参数说明：
        - sample_rate: 采样率（Hz），需与 PyAudio 录制的 rate 保持一致（此处为 16000）；
        - chunk_size: 每帧采样点数，即主循环中一次 read 的长度（此处为 512）。

        内部设计：
        - history_len: 维护约 1 秒钟的 RMS 历史，用于估计环境底噪；
        - rms_history: 使用 deque 实现的环形缓冲区，自动丢弃最旧值。
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size

        # 约 1 秒对应多少帧：16000 / 512 ≈ 31 帧
        self.history_len = max(1, int(sample_rate / chunk_size))
        self.rms_history: deque[float] = deque(maxlen=self.history_len)

        # === 可调参数（根据多次数据采集得到的经验区间） ===
        # 能量突变倍数阈值：当前帧能量需要是背景平均能量的多少倍才算惊吓
        self.scare_ratio_threshold: float = 12.0

        # 绝对最小 RMS 阈值：防止在极低噪声环境下，微小变化也被放大为“多倍”
        self.min_abs_rms: float = 0.04

        # 说话段抑制参数（基于 RMS 持续时间，避免“长时间说话”触发惊吓）
        # 当 in_speech_like = True 时，物理引擎完全不触发 Scare，只更新背景能量。
        self.speech_rms_floor: float = 0.05
        self.speech_onset_frames: int = 4
        self.speech_release_frames: int = 1
        self._speech_like_counter: int = 0
        self.in_speech_like: bool = False

        # 冷却帧数：一次“惊吓”触发后，短时间内不再重复触发（防止连续多次触发）
        self.cooldown_frames: int = 0

    def calculate_rms(self, samples_np: np.ndarray) -> float:
        """
        计算当前帧的 RMS（均方根能量）。

        参数：
        - samples_np: 已归一化到 [-1, 1] 范围的 float32 一维数组。

        返回：
        - 当前帧的 RMS 能量值（0 ~ 1 之间，一般环境噪声在 0.001~0.02 左右）。
        """
        return float(np.sqrt(np.mean(np.square(samples_np)) + 1e-12))

    def process_and_detect(self, samples_np: np.ndarray, speech_prob: float) -> str | None:
        """
        主检测接口：输入当前帧音频，输出是否触发“惊吓”。

        参数：
        - samples_np: 当前帧音频数据（float32、一维、已除以 32768 归一化）。
        - speech_prob: 当前帧被 VAD 判定为“人声”的概率（0~1），用于避免把说话开头当成惊吓。

        返回：
        - "Scare"：检测到明显的瞬时能量冲击；
        - None：未检测到惊吓事件。
        """
        current_rms = self.calculate_rms(samples_np)

        # --- 0) 基于 RMS 持续时间，判断当前是否处于“类似说话”的长事件中 ---
        if current_rms > self.speech_rms_floor:
            self._speech_like_counter = min(
                self._speech_like_counter + 1, self.speech_onset_frames
            )
        else:
            self._speech_like_counter = max(self._speech_like_counter - 1, 0)

        if not self.in_speech_like and self._speech_like_counter >= self.speech_onset_frames:
            self.in_speech_like = True
        elif self.in_speech_like and self._speech_like_counter <= self.speech_release_frames:
            self.in_speech_like = False

        if self.in_speech_like:
            self.rms_history.append(current_rms)
            return None

        # --- 1) 利用 VAD 实时概率，提前识别“可能是说话开头”的情况 ---
        if speech_prob > 0.3:
            self.rms_history.append(current_rms)
            return None

        # --- 2) 若仍处于冷却期，仅更新历史，不进行判定 ---
        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1
            self.rms_history.append(current_rms)
            return None

        # --- 3) 有足够历史数据时，计算动态背景能量并执行惊吓判定 ---
        if len(self.rms_history) > 5:
            avg_rms = float(np.mean(self.rms_history))

            if (
                avg_rms > 0.0
                and current_rms > avg_rms * self.scare_ratio_threshold
                and current_rms > self.min_abs_rms
            ):
                self.cooldown_frames = 20
                self.rms_history.append(current_rms)
                return "Scare"

        self.rms_history.append(current_rms)
        return None


