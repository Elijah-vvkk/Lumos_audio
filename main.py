import sherpa_onnx
import pyaudio
import numpy as np

from paraformer_asr import ParaformerASR
from spinal_router import SpinalReflexRouter
from lumos_brain import LumosBrain


"""
主程序：VAD + 组件二 Paraformer ASR + 组件三 本地路由 + 组件四 LLM 大脑
------------------------------------------------
职责概览：
1. 使用 sherpa_onnx + silero_vad.onnx 进行实时 VAD 人声检测；
2. 当 VAD 状态从“正在说话”切换为“......”（即 Endpoint）时，
   将刚才缓存的整段语音送入 Paraformer 离线 ASR 模块进行转录；
3. 组件三（脊髓反射路由）对 ASR 文本做 Ignore / Subtle / Active 分类；
4. 组件四（LLM 大脑）对 Active/Subtle 类别调用本地 Ollama，生成 Lumos 的回复。

说明：
- 组件一（惊吓检测）已经独立到 `组件1_惊吓/` 中，此处暂不接入；
- 组件二（ASR）使用本地 Paraformer 模型，需要提前在 `model_ASR/` 中准备模型文件；
- 组件四（LLM）需要本地 Ollama 服务运行在 http://localhost:11434，并已 pull qwen2.5-vl:4b-instruct。
"""


def main():
    # ========================= VAD 模型配置模块 =========================
    model_config = sherpa_onnx.VadModelConfig()
    # 指定本地 silero_vad.onnx 路径（相对路径即可，要求文件真实存在且为有效 ONNX）
    model_config.silero_vad.model = "./silero_vad.onnx"
    # 判定“开始说话”的最短持续时间（秒），可过滤极短脉冲噪声
    model_config.silero_vad.min_speech_duration = 0.25
    # 判定“结束说话”的最短静音时间（秒），数值越大，句尾越“拖尾”
    model_config.silero_vad.min_silence_duration = 0.5
    # 概率阈值，越大越保守（更难认为是“有人说话”）
    model_config.silero_vad.threshold = 0.85
    # 采样率必须与后面 PyAudio 录制的 rate 一致，这里统一用 16kHz
    model_config.sample_rate = 16000

    # ====================== VAD 检测器初始化模块 ========================
    vad = sherpa_onnx.VoiceActivityDetector(
        config=model_config,
        buffer_size_in_seconds=30,
    )

    # ====================== 组件二：Paraformer ASR 模块 =================
    # 说明：
    # - 需要你在项目根目录下创建 `models_asr/` 文件夹，并放好：
    #   * models_asr/model.int8.onnx
    #   * models_asr/tokens.txt
    # - 采样率固定为 16000，与 VAD / 录音保持一致。
    # 注意：这里的路径与 paraformer_asr.ParaformerASR 中的默认保持一致（model_ASR/）
    asr = ParaformerASR(
        model_path="./model_ASR/model.int8.onnx",
        tokens_path="./model_ASR/tokens.txt",
    )

    # ====================== 组件三：脊髓反射路由模块 =====================
    # 使用本地 m3e-small 向量模型 + routing_seeds.json 种子库，
    # 对每次 ASR 文本做 Ignore / Subtle / Active 路由决策。
    router = SpinalReflexRouter()

    # ====================== 组件四：LLM 大脑认知层 =====================
    # 使用本地 Ollama 服务（Qwen3-VL-4B），对 Active/Subtle 类别生成 Lumos 的回复。
    # 注意：需要确保 Ollama 服务已启动，且模型已 pull。
    brain = LumosBrain(model_name="qwen3-vl:4b-instruct")

    # ======================== 音频流设置模块 ===========================
    chunk_size = 512  # 每次处理的采样点数
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        frames_per_buffer=chunk_size,
    )

    print("=== Lumos 全链路测试启动 ===")
    print("提示：实时检测“正在说话 / ......”，在说话结束时进行一次完整转录。")
    print("组件三（路由）会判定 Ignore / Subtle / Active，组件四（LLM）会生成 Lumos 回复。")
    print("按下 Ctrl+C 停止测试\n")

    # === 语音缓存与状态变量 ===
    # audio_buffer: 用于缓冲当前一句话期间的所有音频帧（float32，一维数组）
    audio_buffer: list[np.ndarray] = []
    # pre_speech_buffer: 环形缓冲区，保存最近若干帧的音频，作为“说话前的预卷”（解决首字被截问题）
    # 这里保存约 0.5 秒的音频：16000 / 512 ≈ 31 帧/秒，取 16 帧 ≈ 512ms
    pre_speech_buffer: list[np.ndarray] = []
    max_pre_speech_frames = 16
    # prev_is_speech: 记录上一帧的 VAD 状态，用于检测 “True -> False / False -> True” 的边界
    prev_is_speech: bool = False

    try:
        while True:
            samples = stream.read(chunk_size, exception_on_overflow=False)
            samples_np = (
                np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
            )

            # 将采样喂给 VAD
            vad.accept_waveform(samples_np)

            # 当前帧是否为人声（Sherpa-Onnx C++ 底层会不断更新状态）
            is_speech = vad.is_speech_detected()

            # ============ 0) 预卷缓冲：始终记录最近若干帧的原始音频 ============
            pre_speech_buffer.append(samples_np)
            if len(pre_speech_buffer) > max_pre_speech_frames:
                # 超出长度则丢弃最早的一帧，形成“滑动窗口”
                pre_speech_buffer.pop(0)

            # ============ 1) 语音缓存逻辑（在“正在说话”期间持续收集） ============
            if is_speech:
                # 若刚从“静音 -> 说话”切换，先把预卷中的内容作为句首补偿进缓存
                if not prev_is_speech and pre_speech_buffer:
                    audio_buffer = list(pre_speech_buffer)
                # 再追加当前帧
                audio_buffer.append(samples_np)
                state = "【正在说话】"
            else:
                state = "......"

            # ============ 2) Endpoint 检测：从 说话 -> 静音 的边界 ============
            if prev_is_speech and not is_speech and audio_buffer:
                # 将缓存的所有帧拼接成一个完整的一句话音频片段
                full_audio = np.concatenate(audio_buffer, axis=0)
                audio_buffer = []  # 清空缓存，准备下一句话

                # 调用组件二 Paraformer ASR 进行转录
                try:
                    text = asr.transcribe(full_audio)
                except Exception as e:  # pragma: no cover
                    text = f"[ASR 出错: {e}]"

                # === 组件三：脊髓反射路由 ===
                # 说明：
                # - 这里只做本地语义判定，不调用任何云端 LLM；
                # - 后续若集成组件四（LLM），只需在 Active 分支中接入即可。
                category, score = router.route(text)

                # 在新行打印转录结果和路由决策，避免被状态行覆盖
                print(f"\n[ASR 转录结果] {text}")
                print(f"[Spinal Router] category={category}, score={score:.3f}")

                # === 组件四：LLM 大脑认知层 ===
                # 根据路由类别，决定是否调用 LLM 生成 Lumos 的回复
                if category == "Ignore":
                    # 完全忽略：既不动 LLM，也不做额外动作
                    pass
                elif category in ("Subtle", "Active"):
                    # Subtle 和 Active 都需要调用 LLM，但反应程度不同
                    try:
                        response = brain.generate_response(text, category)
                        print(
                            f"[Lumos Brain] target={response['target']}, "
                            f"action={response['action_code']}, "
                            f"reply=\"{response['reply_text']}\""
                        )
                        # 这里可以将 response 传递给 UI/动画系统，执行对应的动作
                        # 例如：根据 action_code 播放动画，显示 reply_text 气泡等
                    except Exception as e:
                        print(f"[Lumos Brain] 调用失败: {e}")

            # 更新上一次的 VAD 状态
            prev_is_speech = is_speech

            # 实时输出 VAD 状态
            print(f"\r状态: {state} | 麦克风实时输入中...", end="")

    except KeyboardInterrupt:
        print("\n测试结束")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    main()


