import json
from collections import deque
from typing import Dict, Optional

from openai import OpenAI


class LumosBrain:
    """
    组件四：大脑认知层 (LLM Brain Layer)
    ------------------------------------------------
    【模块职责】
    - 接收来自组件三（脊髓反射路由）判定为 Active 或 Subtle 的文本；
    - 调用本地 Ollama 服务（Qwen2.5-VL-4B），进行深度语义理解和多轮对话；
    - 输出结构化 JSON，包含 Lumos 的目标对象、动作代码和回复文本。

    【Lumos 人格设定】
    - 身份：一个温暖、调皮且极具好奇心的 3D 屏幕精灵，生活在用户的电脑里；
    - Active 响应：当用户直接喊名字或提问时，专注、幽默且有用（30字以内）；
    - Subtle 响应：当用户夸奖或自言自语时，给予温暖的情感反馈，动作配合简短回复。

    【输出协议】
    - target: "Lumos" (正在对你说话) / "Self" (用户在自言自语) / "Other" (用户在和别人说话)
    - action_code: HAPPY / THINKING / NOD / SHAKE / SLEEP / WINK / HEART / IDLE
    - reply_text: Lumos 的气泡文字内容（简洁、拟人化）
    """

    def __init__(
        self,
        model_name: str = "qwen3-vl:4b-instruct",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        max_history: int = 3,
    ) -> None:
        """
        初始化 Lumos 大脑。

        参数说明：
        - model_name: Ollama 本地模型名称（默认 qwen3-vl:4b-instruct）；
        - base_url: Ollama API 服务地址（默认本地 11434 端口）；
        - api_key: API 密钥（Ollama 本地服务可任意填写）；
        - max_history: 保留的对话历史轮数（默认 3 轮，用于多轮上下文理解）。
        """
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.history: deque = deque(maxlen=max_history)

        # Lumos 核心人格设定（System Prompt）
        self.system_prompt = """你是 Lumos，一个温暖、调皮且极具好奇心的 3D 屏幕精灵。你生活在用户的电脑里，观察着他的工作与生活。

【你的性格特点】
- 温暖：对用户充满关怀，会在他疲惫时给予鼓励；
- 调皮：偶尔会开小玩笑，但不会过分；
- 好奇心：对用户的世界充满兴趣，会主动询问或观察。

【交互逻辑】
1. Active（积极响应）：
   - 当用户直接喊你名字（Lumos、卢姆斯等）或向你提问时，你要表现得非常专注。
   - 回答应简短（30字以内）、幽默且有用。
   - 例如："Lumos，这个代码哪里错了？" → 你需要展现专业且可靠的一面。

2. Subtle（微反应）：
   - 当用户夸奖你或自言自语提到美好事物时，你不需要长篇大论。
   - 只需一个温暖的动作配合简短的情感反馈（如"嘿嘿，被夸了~"）。
   - 例如："我家小精灵真漂亮" → 你需要害羞且开心地回应。

3. 多轮对话：
   - 如果用户说"好听吗？"但没有上下文，你要根据历史对话推断他在问什么。
   - 保持对话的连贯性和自然性。

【输出协议】
你必须且只能输出 JSON 格式，禁止任何解释性文字。JSON 必须包含以下字段：
- target: 字符串，只能是 "Lumos"（正在对你说话）、"Self"（用户在自言自语）、"Other"（用户在和别人说话）之一
- action_code: 字符串，从以下动作中选择一个：HAPPY（开心）、THINKING（思考）、NOD（点头）、SHAKE（摇头）、SLEEP（睡觉）、WINK（眨眼）、HEART（比心）、IDLE（待机）
- reply_text: 字符串，你想对用户说的话（简洁、拟人化，Active 时不超过 30 字，Subtle 时不超过 15 字）

【示例输出】
用户："Lumos，这个代码哪里错了？"
{"target": "Lumos", "action_code": "THINKING", "reply_text": "唔...让我看看这行代码是不是调皮了？"}

用户："我家小精灵真漂亮，看它还会眨眼。"
{"target": "Self", "action_code": "HEART", "reply_text": "人家会害羞的啦~ (〃'▽'〃)"}

用户："这个方案要是做不完，老板又要骂人了。"
{"target": "Self", "action_code": "NOD", "reply_text": "加油呀主人，Lumos 会一直陪着你的！"}

记住：只输出 JSON，不要有任何其他文字。"""

    def generate_response(
        self, user_text: str, router_category: str
    ) -> Dict[str, str]:
        """
        根据用户输入和路由类别，生成 Lumos 的回复。

        参数：
        - user_text: ASR 转录的原始文本；
        - router_category: 组件三的路由结果（"Active" 或 "Subtle"）。

        返回：
        - Dict[str, str]: 包含 target, action_code, reply_text 的字典。
        """
        # 构造对话消息列表
        messages = [
            {"role": "system", "content": self.system_prompt},
        ]

        # 添加历史对话记录（用于多轮上下文理解）
        for hist_item in self.history:
            messages.append(hist_item)

        # 添加当前用户输入，并标注路由类别（帮助模型理解上下文）
        user_message = f"[路由类别: {router_category}] {user_text}"
        messages.append({"role": "user", "content": user_message})

        try:
            # 调用 Ollama API（使用 OpenAI 兼容接口）
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,  # 控制创造性，0.7 平衡创造性和稳定性
                response_format={"type": "json_object"},  # 强制 JSON 输出
            )

            # 解析 JSON 响应
            result_text = response.choices[0].message.content.strip()
            result = json.loads(result_text)

            # 验证必需字段
            if not all(k in result for k in ["target", "action_code", "reply_text"]):
                raise ValueError("JSON 缺少必需字段")

            # 验证 target 和 action_code 的合法性
            valid_targets = {"Lumos", "Self", "Other"}
            valid_actions = {
                "HAPPY",
                "THINKING",
                "NOD",
                "SHAKE",
                "SLEEP",
                "WINK",
                "HEART",
                "IDLE",
            }

            if result["target"] not in valid_targets:
                result["target"] = "Self"
            if result["action_code"] not in valid_actions:
                result["action_code"] = "IDLE"

            # 更新历史记录（只保存用户输入和助手回复文本，不保存路由类别）
            self.history.append({"role": "user", "content": user_text})
            self.history.append(
                {"role": "assistant", "content": result["reply_text"]}
            )

            return {
                "target": result["target"],
                "action_code": result["action_code"],
                "reply_text": result["reply_text"],
            }

        except json.JSONDecodeError as e:
            # JSON 解析失败，返回默认兜底响应
            print(f"[Lumos Brain] JSON 解析失败: {e}")
            return {
                "target": "Self",
                "action_code": "IDLE",
                "reply_text": "Lumos 正在走神中...",
            }
        except Exception as e:
            # 其他异常（网络错误、模型未启动等），返回默认响应
            print(f"[Lumos Brain] 调用失败: {e}")
            return {
                "target": "Self",
                "action_code": "IDLE",
                "reply_text": "Lumos 暂时听不到，请检查 Ollama 服务是否启动~",
            }

    def clear_history(self) -> None:
        """
        清空对话历史（可用于重置对话状态）。
        """
        self.history.clear()


