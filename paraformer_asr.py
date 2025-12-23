import sherpa_onnx
import numpy as np


class ParaformerASR:
    """
    组件二：ASR 转录模块 (Paraformer Local Transcriber)
    ------------------------------------------------
    【模块职责】
    - 接收由 VAD 截断得到的一整句话音频片段（numpy float32 一维数组）；
    - 调用 Sherpa-Onnx 的 Paraformer 离线识别模型进行本地转录；
    - 返回识别出的文本字符串。

    【模型文件要求】
    - 请在项目根目录下创建 `model_ASR/` 文件夹，并放入：
      * `model.int8.onnx`  —— Paraformer 主模型文件
      * `tokens.txt`       —— 词表文件
    - 默认采样率为 16000 Hz，应与前端采集保持一致。
    """

    def __init__(
        self,
        model_path: str = "./model_ASR/model.int8.onnx",
        tokens_path: str = "./model_ASR/tokens.txt",
        sample_rate: int = 16000,
    ) -> None:
        """
        初始化 Paraformer 离线识别引擎。

        参数说明：
        - model_path: Paraformer ONNX 模型路径；
        - tokens_path: 词表文件路径；
        - sample_rate: 音频采样率（Hz），应与前端录音保持一致。
        """
        self.sample_rate = sample_rate

        # 注意：当前 sherpa_onnx 版本中，OfflineRecognizer 的 __init__ 不接收 config 参数，
        # 需要使用官方提供的工厂方法 from_paraformer 来创建识别器实例。
        # 从报错信息来看，你本机版本的 from_paraformer 只接受“位置参数”，
        # 且内部会把第 4 个参数当成 FeatureExtractorConfig 的 sampling_rate 使用。
        # 因此前 4 个参数按如下顺序传入：
        #   paraformer_model, tokens, num_threads, sample_rate
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            model_path,      # paraformer_model
            tokens_path,     # tokens
            2,               # num_threads
            self.sample_rate # sampling_rate（在你这版实现里会被用作 FeatureExtractorConfig.sampling_rate）
        )

    def transcribe(self, audio_data: np.ndarray) -> str:
        """
        对单个完整语音片段进行转录。

        输入：
        - audio_data: float32、一维 numpy 数组，范围约为 [-1, 1]，采样率与 self.sample_rate 一致。

        输出：
        - 文本字符串（去掉首尾空白）。
        """
        if audio_data.ndim != 1:
            raise ValueError("audio_data 必须是一维 numpy 数组")

        # 创建离线识别流并送入波形
        stream = self.recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, audio_data.astype(np.float32))

        # 解码并获取结果
        self.recognizer.decode_stream(stream)
        result = stream.result
        return (result.text or "").strip()


