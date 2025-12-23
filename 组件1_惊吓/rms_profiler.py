from collections import deque
import time

import sherpa_onnx
import pyaudio
import numpy as np


def main():
    """
    模块：RMS / 说话概率数据采集程序（组件一 - 惊吓调参辅助工具）
    ------------------------------------------------
    作用：
    - 在与你正式程序完全相同的采样配置下，持续打印每一帧的：
      * 帧序号 / 时间戳
      * 当前 RMS 能量（current_rms）
      * 背景 RMS 均值（avg_rms，约 1 秒窗口）
      * 语音概率（speech_prob）
      * 是否被 VAD 判定为“正在说话”（is_speech）
    - 你可以：
      * 只拍手/做惊吓动作，观察这些值的典型范围；
      * 只正常说话，观察这些值的典型范围；
      然后据此调整 PhysicalReflexEngine 中的参数。

    使用方式：
    1. 在虚拟环境中运行：python 组件1_惊吓/rms_profiler.py
    2. 先保持安静几秒，观察“环境底噪”的 RMS / avg_rms；
    3. 正常说话几秒，观察说话时的 RMS / speech_prob；
    4. 拍手或做惊吓动作几次，观察突发事件的 RMS / avg_rms 比值。
    """

    # === 1. VAD 配置，与主程序保持一致 ===
    model_config = sherpa_onnx.VadModelConfig()
    model_config.silero_vad.model = "./silero_vad.onnx"
    model_config.silero_vad.min_speech_duration = 0.25
    model_config.silero_vad.min_silence_duration = 0.5
    model_config.silero_vad.threshold = 0.85
    model_config.sample_rate = 16000

    vad = sherpa_onnx.VoiceActivityDetector(
        config=model_config,
        buffer_size_in_seconds=30,
    )

    # === 2. 音频输入配置，与主程序保持一致 ===
    chunk_size = 512
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        frames_per_buffer=chunk_size,
    )

    # === 3. 背景 RMS 统计（约 1 秒窗口） ===
    history_len = max(1, int(16000 / chunk_size))  # ~1 秒
    rms_history: deque[float] = deque(maxlen=history_len)

    print("=== Lumos RMS / VAD 数据采集模式（组件一_惊吓） ===")
    print("提示：")
    print("  - 先保持安静几秒，记下环境 avg_rms 的典型值；")
    print("  - 然后正常说话几秒，观察 current_rms / speech_prob；")
    print("  - 最后拍手/关门/做惊吓动作，观察 current_rms / (current_rms / avg_rms)。")
    print("按 Ctrl+C 结束采集。\n")

    frame_index = 0
    t_start = time.time()

    try:
        while True:
            samples = stream.read(chunk_size, exception_on_overflow=False)
            samples_np = (
                np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
            )

            # 1) 计算当前帧 RMS
            current_rms = float(
                np.sqrt(np.mean(np.square(samples_np)) + 1e-12)
            )

            # 2) 喂给 VAD，获取语音概率与说话状态
            vad.accept_waveform(samples_np)
            try:
                speech_prob = float(vad.get_last_speech_probability())
            except AttributeError:
                speech_prob = 0.0
            is_speech = vad.is_speech_detected()

            # 3) 更新背景 RMS 历史并计算平均
            rms_history.append(current_rms)
            avg_rms = float(np.mean(rms_history)) if rms_history else 0.0
            ratio = (current_rms / avg_rms) if avg_rms > 0 else 0.0

            # 4) 打印一行数据（便于对比不同场景）
            elapsed = time.time() - t_start
            print(
                f"t={elapsed:6.2f}s | frame={frame_index:5d} | "
                f"RMS={current_rms:8.5f} | avg_RMS={avg_rms:8.5f} | "
                f"ratio={ratio:6.2f} | speech_prob={speech_prob:5.2f} | "
                f"is_speech={is_speech}"
            )

            frame_index += 1

    except KeyboardInterrupt:
        print("\n采集结束")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    main()


