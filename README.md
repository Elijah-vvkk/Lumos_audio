## 项目简介：Lumos 实时语音交互管线

本项目实现了一个完整的 **本地实时语音交互系统**，核心目标是让 3D 桌宠 **Lumos** 拥有类似人类「听觉–脊髓–大脑」的反射链路：

- **主架构**：麦克风 → VAD → ASR → 语义路由（向量）→ 本地 LLM（Ollama）→ 动作 & 气泡回复  
- **完全本地化**：
  - 语音检测与转写：基于 `sherpa_onnx` + Paraformer 模型
  - 语义路由：基于 `sentence-transformers` + `m3e-small` 向量模型
  - 大脑认知层：基于本地 `Ollama` + `qwen3-vl:4b-instruct`

当前已经实现并打通的组件：

- 组件一：物理反射层（惊吓检测）——独立于主循环，用于检测非语音类突发大声
- 组件二：ASR 转录模块（Paraformer 本地识别）
- 组件三：脊髓反射层（向量路由）
- 组件四：大脑认知层（LLM Brain Layer, Lumos 人格）

---

## 整体架构与数据流

### 主数据流（主程序 `main.py`）

1. **麦克风采集**
   - 使用 `PyAudio` 以 16 kHz / 单声道采集音频，按 `chunk_size=512` 帧实时读取。

2. **组件零：VAD（Voice Activity Detection）**
   - 框架：`sherpa_onnx.VoiceActivityDetector` + `silero_vad.onnx`
   - 作用：判定当前是否为人声（`is_speech_detected()`）。
   - 参数要点：
     - `min_speech_duration = 0.25`
     - `min_silence_duration = 0.5`
     - `threshold = 0.85`

3. **预卷缓冲（Pre-roll Buffer）**
   - 为解决「首字被截断」问题，维护一个短时滑动窗口：
     - 始终缓存最近 `max_pre_speech_frames` 帧音频（约 0.5s）。
     - 当 VAD 从「静音 → 说话」切换时，把这段预卷一起并入 ASR 缓冲。

4. **组件二：ASR 转录模块（Paraformer）**
   - 文件：`paraformer_asr.py`
   - 类：`ParaformerASR`
   - 框架：`sherpa_onnx.OfflineRecognizer.from_paraformer(...)`
   - 模型文件：
     - `./model_ASR/model.int8.onnx`
     - `./model_ASR/tokens.txt`
   - 流程：
     1. VAD 检测到从「说话 → 静音」的边界（Endpoint）
     2. 将整句缓存音频 `full_audio` 送入 `ParaformerASR.transcribe(...)`
     3. 得到一句完整的中文文本字符串 `text`

5. **组件三：脊髓反射层（向量语义路由）**
   - 文件：`spinal_router.py`
   - 类：`SpinalReflexRouter`
   - 框架：`sentence-transformers` + `moka-ai/m3e-small`
   - 配置文件：`routing_seeds.json`
   - 职责：
     - 将 ASR 文本映射为向量
     - 与 `routing_seeds.json` 中的种子句向量计算余弦相似度
     - 判定类别：`Active / Subtle / Ignore`
   - 特点：
     - **唤醒词别名表（wake_aliases）**：
       - 针对 Lumos 的各种 ASR 错误（Lumas, Loomis, Rumos, 卢姆斯, lumous 等），做集中管理
       - 若句首前 1–2 个 token 命中别名，或与 `"lumos"` 编辑距离 ≤ 1，则直接判定为 `Active`
     - 余弦相似度阈值：
       - `active_threshold = 0.80`
       - `subtle_threshold = 0.80`
     - JSON 种子文件允许大小写键名：`active/Active` 等，内部统一归一化为 `"Active" / "Subtle" / "Ignore"`。

6. **组件四：大脑认知层（LumosBrain + 本地 LLM）**
   - 文件：`lumos_brain.py`
   - 类：`LumosBrain`
   - 框架：
     - `openai` Python SDK（调用本地 Ollama 的 OpenAI 兼容接口）
     - 本地 LLM 模型：`qwen3-vl:4b-instruct`
   - 服务地址：`http://localhost:11434/v1`
   - 作用：
     - 接收组件三判定为 `Active` 或 `Subtle` 的文本
     - 结合最近对话历史，调用本地 LLM 生成「Lumos 视角」的 JSON 回复：
       - `target`: `"Lumos" | "Self" | "Other"`
       - `action_code`: `HAPPY / THINKING / NOD / SHAKE / SLEEP / WINK / HEART / IDLE`
       - `reply_text`: Lumos 气泡文字
   - 历史上下文：
     - 使用 `collections.deque(maxlen=3)` 保存最近 3 轮对话（user + assistant）

---

## 四大组件详细说明

### 组件一：物理反射层（惊吓检测）

- 文件：`组件1_惊吓/physical_reflex.py`
- 核心类：`PhysicalReflexEngine`
- 使用场景：
  - 在 **VAD 判定为非语音** 的时间段，检测拍手、拍桌、关门等「瞬时大能量冲击」
  - 不依赖深度学习，仅使用 RMS + STA/LTA 能量比值，延迟极低
- 核心逻辑：
  1. 计算当前帧 RMS（短时能量 STA）
  2. 维护约 1 秒历史 RMS 作为背景能量 LTA
  3. 若满足：
     - `current_rms > avg_rms * scare_ratio_threshold`
     - 且 `current_rms > min_abs_rms`
     - 则判定为 `"Scare"` 事件
  4. 引入冷却帧数 `cooldown_frames` 避免一次事件多次触发
- 说明：
  - 当前主程序 `main.py` 未直接接入惊吓模块，模块已完整封装，便于未来接入动画系统。

> **模块注释说明（组件一）**  
> 本模块通过维护短时与长时能量比值（STA/LTA），在不依赖任何模型的前提下，快速识别非语言类的高能量脉冲事件（如拍手、关门声）。它只在 VAD 判定为非语音时工作，避免与语音能量混淆，并通过冷却时间防止同一次事件多次触发。参数可通过 `rms_profiler.py` 工具结合实测数据进行调优。

---

### 组件二：ASR 转录模块（Paraformer 本地识别）

- 文件：`paraformer_asr.py`
- 核心类：`ParaformerASR`
- 依赖框架：`sherpa_onnx`
- 使用模型：本地 Paraformer 中文模型（非流式），文件：
  - `./model_ASR/model.int8.onnx`
  - `./model_ASR/tokens.txt`
- 接口：
  - `ParaformerASR.__init__(model_path, tokens_path, sample_rate=16000)`
  - `ParaformerASR.transcribe(audio_data: np.ndarray) -> str`
    - 输入：一维 `float32` 音频数组，采样率 16 kHz
    - 输出：转录后的中文字符串（首尾空格已裁剪）
- 集成位置：
  - `main.py` 中在 VAD 检测到 Endpoint 时，将整句缓存的音频 `full_audio` 送入 `asr.transcribe(...)`。

> **模块注释说明（组件二）**  
> 组件二负责将 VAD 分句后的原始音频片段转写为文本，是整个语音链路中的「耳朵 + 听觉皮层」。通过预卷缓冲机制解决了首字丢失问题，并在 VAD 检测到「说话结束」时一次性完成整句识别。该模块对上层完全屏蔽模型细节，仅暴露 `transcribe` 文本接口，便于后续替换为其他 ASR 模型。

---

### 组件三：脊髓反射层（向量语义路由）

- 文件：`spinal_router.py`
- 核心类：`SpinalReflexRouter`
- 依赖框架：
  - `sentence-transformers`
  - 模型：`moka-ai/m3e-small`（本地自动缓存）
- 配置文件：`routing_seeds.json`
  - 字段：
    - `"wake_aliases"`：各种 Lumos 的 ASR 变体，用于唤醒词检测
    - `"active"`：主动交互类种子句（命令、提问、直接呼叫）
    - `"subtle"`：情感反馈、日常感叹、轻度互动语句
    - `"ignore"`：工作琐事、与他人对话、背景噪音类语句
- 判定流程：
  1. **唤醒词检测 `_detect_wake_word(...)`**（最高优先级）
     - 对句首 1–2 个 token 做：
       - 是否命中 `wake_aliases`（大小写不敏感）
       - 或与 `"lumos"` 编辑距离 ≤ 1
     - 命中 → 直接返回 `"Active", score=1.0`
  2. **向量语义匹配**
     - 使用 `m3e-small` 编码整句文本 → `user_embedding`
     - 对每个类别（Active/Subtle/Ignore）预计算 `seed_embeddings`，并计算：
       - `cos_sim(user_embedding, seed_embeddings[cat])` 的最大值
     - 找出相似度最高的类别 `max_cat` 和得分 `max_score`
  3. **阈值决策**
     - 若 `max_cat == "Active" and max_score >= active_threshold` → `Active`
     - 若 `max_cat == "Subtle" and max_score >= subtle_threshold` → `Subtle`
     - 否则 → `Ignore`

> **模块注释说明（组件三）**  
> 组件三在不调用任何 LLM 的前提下，通过本地向量模型对用户语句进行「脊髓级反射」分类。它优先检测是否在叫 Lumos（唤醒词层），然后再用语义相似度来区分「需要认真回应」（Active）、「只做轻微动作反馈」（Subtle）和「完全忽略」（Ignore）。通过维护可编辑的 `routing_seeds.json`，你可以随时调整 Lumos 对不同语境的敏感度，而不必修改代码。

---

### 组件四：大脑认知层（LumosBrain + 本地 LLM）

- 文件：`lumos_brain.py`
- 核心类：`LumosBrain`
- 依赖框架：
  - `openai`（调本地 Ollama）
  - 本地模型：`qwen3-vl:4b-instruct`
- 服务地址与凭据：
  - `base_url="http://localhost:11434/v1"`
  - `api_key="ollama"`（本地服务可随意填写）
- 人格配置（System Prompt）要点：
  - 角色：温暖、调皮、好奇的 3D 屏幕精灵 Lumos
  - Active：专注、幽默、有用，回复不超过 30 字
  - Subtle：简短温暖的情感反馈，回复不超过 15 字
  - 必须输出严格 JSON：`target / action_code / reply_text`
- 历史上下文管理：
  - `self.history = deque(maxlen=3)`
  - 每轮调用后，记录：
    - `{"role": "user", "content": user_text}`
    - `{"role": "assistant", "content": reply_text}`
- 对外接口：
  - `generate_response(user_text: str, router_category: str) -> Dict[str, str]`
    - `router_category`：来自组件三的分类结果（Active / Subtle）
    - 返回：包含 `target/action_code/reply_text` 的字典
  - `clear_history()`：清空上下文，用于重置对话

> **模块注释说明（组件四）**  
> 组件四是 Lumos 的「大脑」，通过本地 Ollama + Qwen3-VL 模型实现深度语义理解与多轮对话。它根据组件三的路由结果调整反应强度（Active vs Subtle），并将所有输出统一为结构化 JSON，便于 3D 动画层按 `action_code` 播放对应动作，同时在屏幕上显示 `reply_text` 气泡。通过维护短历史上下文，Lumos 能够理解省略主语的追问和连续对话场景。

---

## 主程序 `main.py` 说明

主循环主要完成三个任务：

1. **实时麦克风采集并喂给 VAD**
2. **在「说话期间」缓存音频，并利用预卷缓冲修补句首**
3. **在 Endpoint 时依次调用组件二、三、四完成完整语义处理**

关键流程（简要伪代码示意）：

```python
while True:
    samples_np = read_from_mic()
    vad.accept_waveform(samples_np)
    is_speech = vad.is_speech_detected()

    # 0) 预卷缓冲
    pre_speech_buffer.append(samples_np)
    ...

    # 1) 说话中：缓存音频
    if is_speech:
        if not prev_is_speech:
            audio_buffer = list(pre_speech_buffer)  # 预卷补偿
        audio_buffer.append(samples_np)

    # 2) Endpoint：从 说话 -> 静音
    if prev_is_speech and not is_speech and audio_buffer:
        full_audio = concat(audio_buffer)
        audio_buffer = []

        # 组件二：ASR
        text = asr.transcribe(full_audio)

        # 组件三：路由
        category, score = router.route(text)

        # 组件四：LLM（仅在 Subtle / Active 时调用）
        if category in ("Subtle", "Active"):
            resp = brain.generate_response(text, category)
            # resp: {target, action_code, reply_text}
            # 交给 UI / 动画层处理
```

---

## 运行环境与依赖

### Python 环境

- 推荐 Python 3.12 + 虚拟环境（项目中已包含 `venv/` 示例）

### 主要依赖库

- 音频与 VAD / ASR：
  - `sherpa_onnx`
  - `pyaudio`
  - `numpy`
- 组件一（惊吓检测）：
  - 只依赖 `numpy`（数学运算）
- 组件三（向量路由）：
  - `sentence-transformers`
  - `torch`（需版本 ≥ 2.6，且与当前 numpy 兼容）
- 组件四（大脑认知层）：
  - `openai`（调用本地 Ollama）
  - 本地 Ollama 服务 + 模型 `qwen3-vl:4b-instruct`

> 具体安装步骤可参考 `组件四开发说明.md` 中的说明。

---

## 项目文件结构（简要）

- `main.py`  
  主程序，串联 VAD + ASR + 向量路由 + LLM 大脑的完整实时循环。

- `paraformer_asr.py`  
  组件二：封装 Paraformer ASR 的简单类接口。

- `spinal_router.py`  
  组件三：向量语义路由（m3e-small + routing_seeds.json + 唤醒词机制）。

- `lumos_brain.py`  
  组件四：Lumos 大脑认知层（Ollama + Qwen3-VL，本地 LLM）。

- `routing_seeds.json`  
  语义路由种子配置（Active/Subtle/Ignore + 唤醒词 aliases）。

- `组件1_惊吓/physical_reflex.py`  
  组件一：物理反射层（惊吓检测）。

- `组件1_惊吓/rms_profiler.py`  
  用于采集环境与语音/惊吓的 RMS 数据，辅助调参。

- `组件四开发说明.md`  
  组件四的详细开发文档与调试说明。

---

## 后续可扩展方向

- **UI / 动画接入**：
  - 将组件四输出的 `action_code` 与 Unity/Unreal 等 3D 引擎的动画状态机绑定
  - 将 `reply_text` 显示为桌宠头顶的对话气泡

- **视觉输入（利用 Qwen-VL 能力）**：
  - 截屏当前窗口，编码为 Base64 后随对话一起发送给模型
  - 让 Lumos 真的「看到」你在写的代码 / 文档，做出更贴切的陪伴反馈

- **更精细的路由层**：
  - 将 Ignore / Subtle / Active 进一步细分为更多子意图（例如「查资料」「写代码」「情绪安抚」等）
  - 为不同意图配置不同的动画和语言风格

---

以上 README 总结了当前项目的整体架构、四个组件的职责、使用框架与实现逻辑，便于后续维护与扩展。若你有新的交互场景（例如专门的「加班安抚模式」或「学习陪伴模式」），可以在组件三的路由规则和组件四的人格设定上继续累积与微调。  


