import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util


class SpinalReflexRouter:
    """
    组件三：脊髓反射层 (Vector Semantic Router)
    ------------------------------------------------
    【模块职责】
    - 基于本地向量模型 m3e-small，将 ASR 文本映射到语义空间；
    - 与预设的 Ignore / Subtle / Active 三类种子句向量做相似度匹配；
    - 在打到云端 LLM 之前，先根据相似度做“脊髓级路由决策”：
        * Active : 需要真正调用 LLM，产生语义回复；
        * Subtle : 只做本地动作/表情反馈，不调用 LLM；
        * Ignore : 完全忽略，当作环境对话或噪声。

    【种子语料来源】
    - 默认从项目根目录下的 `routing_seeds.json` 读取；
    - 若文件不存在或解析失败，则回退到代码内置的一小组默认种子。
    """

    def __init__(
        self,
        model_name: str = "moka-ai/m3e-small",
        seeds_path: str = "./routing_seeds.json",
        active_threshold: float = 0.80,
        subtle_threshold: float = 0.80,
    ) -> None:
        """
        初始化脊髓反射路由器。

        参数说明：
        - model_name: SentenceTransformer 模型名（默认 m3e-small，本地自动缓存）；
        - seeds_path: 种子语料 JSON 文件路径；
        - active_threshold: 判定为 Active 的相似度阈值；
        - subtle_threshold: 判定为 Subtle 的相似度阈值。
        """
        self.model_name = model_name
        self.seeds_path = seeds_path
        self.active_threshold = active_threshold
        self.subtle_threshold = subtle_threshold

        # 1) 加载本地向量模型（首轮会自动下载，之后走本地缓存）
        self.model = SentenceTransformer(self.model_name)

        # 2) 加载或构造种子语料库
        self.seeds: Dict[str, List[str]] = self._load_seeds()

        # 3) 唤醒词别名表（用于在向量匹配前做“叫名字就激活”的快速判定）
        self.wake_aliases: List[str] = self._build_wake_aliases()

        # 4) 预计算所有种子句子的向量，避免每次重复 encode
        #    结构：{"Active": tensor[N_a, D], "Subtle": tensor[N_s, D], ...}
        self.seed_embeddings: Dict[str, torch.Tensor] = {
            category: self.model.encode(texts, convert_to_tensor=True)
            for category, texts in self.seeds.items()
        }

    # ======================= 内部工具方法 =======================

    def _load_seeds(self) -> Dict[str, List[str]]:
        """
        从 JSON 文件读取路由种子列表，并做大小写归一化：

        - 外部 JSON 可以使用 "Active"/"Subtle"/"Ignore"
          也可以使用 "active"/"subtle"/"ignore"；
        - 本方法会统一映射为 "Active" / "Subtle" / "Ignore" 三个 key。

        若文件不存在或格式错误，则回退到内置默认种子。
        """
        default_seeds: Dict[str, List[str]] = {
            "Active": [
                "Lumos",
                "卢姆斯",
                "嘿卢姆斯",
                "小家伙你在吗",
                "帮我个忙",
                "帮我写段代码",
                "解释一下这个逻辑",
                "翻译一下这段话",
                "帮我查个资料",
                "帮我做个计划",
            ],
            "Subtle": [
                "你好漂亮",
                "真可爱",
                "你真聪明",
                "摸摸头",
                "给你个赞",
                "真棒",
                "好厉害呀",
                "你会跳舞吗",
                "转个圈看看",
                "早安",
                "晚安咯",
            ],
            "Ignore": [
                "好的",
                "我知道了",
                "嗯",
                "啊",
                "哦",
                "原来如此",
                "没关系",
                "我去开个会",
                "今天食堂吃什么",
                "这个Bug还没修好",
            ],
        }

        if not os.path.exists(self.seeds_path):
            return default_seeds

        try:
            with open(self.seeds_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            # 解析失败直接回退默认，保证系统可用
            return default_seeds

        # 将外部 JSON 的 key 做大小写归一化，统一映射到规范类别名
        normalized: Dict[str, List[str]] = {}
        key_map = {
            "active": "Active",
            "subtle": "Subtle",
            "ignore": "Ignore",
        }
        if isinstance(raw, dict):
            for k, v in raw.items():
                if not isinstance(v, list):
                    continue
                canon = key_map.get(str(k).lower())
                if canon is not None:
                    # 只保留字符串条目，避免意外类型
                    normalized[canon] = [str(x) for x in v]

        # 确保三个类别都存在，缺失则补默认
        for key in ["Active", "Subtle", "Ignore"]:
            if key not in normalized or not normalized[key]:
                normalized[key] = default_seeds[key]

        return normalized

    def _build_wake_aliases(self) -> List[str]:
        """
        构建唤醒词别名表：
        - 优先从 routing_seeds.json 中的 "wake_aliases" 字段读取；
        - 若不存在，则从 Active 种子集中提取每条句子的首 token 作为候选。
        - 全部转为小写、strip，过滤空字符串。
        """
        aliases: List[str] = []

        # 1) 从 JSON 顶层的 wake_aliases 读取
        try:
            with open(self.seeds_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and "wake_aliases" in raw:
                vals = raw["wake_aliases"]
                if isinstance(vals, list):
                    aliases.extend(str(x).strip().lower() for x in vals)
        except Exception:
            pass

        # 2) 若仍为空，则退化到从 Active 种子里自动抽取首 token
        if not aliases and "Active" in self.seeds:
            for sent in self.seeds["Active"]:
                s = str(sent).strip().lower()
                if not s:
                    continue
                # 简单按空格切分，取首 token
                first = s.split()[0]
                if first:
                    aliases.append(first)

        # 去重 & 去空
        uniq = sorted({a for a in aliases if a})
        return uniq

    def _levenshtein_distance(self, a: str, b: str) -> int:
        """
        简单的编辑距离实现，用于捕捉 Lumas / Lumox 等接近 Lumos 的变体。
        """
        a, b = a.lower(), b.lower()
        if a == b:
            return 0
        la, lb = len(a), len(b)
        if la == 0:
            return lb
        if lb == 0:
            return la
        dp = [[0] * (lb + 1) for _ in range(la + 1)]
        for i in range(la + 1):
            dp[i][0] = i
        for j in range(lb + 1):
            dp[0][j] = j
        for i in range(1, la + 1):
            for j in range(1, lb + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # 删除
                    dp[i][j - 1] + 1,      # 插入
                    dp[i - 1][j - 1] + cost,  # 替换
                )
        return dp[la][lb]

    def _detect_wake_word(self, user_text: str) -> bool:
        """
        唤醒词检测：
        - 只看句子前 1~2 个“词”（按空格粗略切分）；
        - 若命中 wake_aliases 中任意一项，或与 "lumos" 的编辑距离 <= 1，
          则认为是对 Lumos 的招呼，直接走 Active 路由。
        """
        if not user_text:
            return False

        text = user_text.strip().lower()
        if not text:
            return False

        # 粗略按空格切分英文片段；中文会整句在一个 token 里，但我们主要看别名匹配
        tokens = text.split()
        if not tokens:
            tokens = [text]

        # 只看前 2 个 token，防止长句噪声
        for tok in tokens[:2]:
            t = tok.strip()
            if not t:
                continue
            # 1) 直接在别名表中
            if t in self.wake_aliases:
                return True
            # 2) 与 "lumos" 的编辑距离足够近
            if self._levenshtein_distance(t, "lumos") <= 1:
                return True

        return False

    # ========================= 对外主接口 =========================

    def route(self, user_text: str) -> Tuple[str, float]:
        """
        对 ASR 输出的一整句文本做路由决策。

        输入：
        - user_text: ASR 转写得到的完整中文句子。

        输出：
        - (category, score)
          * category: "Active" / "Subtle" / "Ignore"
          * score   : 当前句子与被选中类别种子中最相似样本的余弦相似度（0~1）。
        """
        if not user_text or not user_text.strip():
            return "Ignore", 0.0

        # 1) 硬规则：唤醒词检测（优先级最高）
        if self._detect_wake_word(user_text):
            return "Active", 1.0

        # 2) 将用户文本编码为向量
        user_embedding: torch.Tensor = self.model.encode(
            user_text.strip(), convert_to_tensor=True
        )

        # 3) 计算与每个类别种子集合的最高相似度
        results: Dict[str, float] = {}
        for category, seed_emb in self.seed_embeddings.items():
            if seed_emb.numel() == 0:
                results[category] = 0.0
                continue
            cosine_scores = util.cos_sim(user_embedding, seed_emb)  # [1, N]
            results[category] = float(torch.max(cosine_scores))

        # 4) 找出相似度最高的类别
        max_cat = max(results, key=results.get)
        max_score = results[max_cat]

        # 5) 根据阈值做最终路由判断
        if max_cat == "Active" and max_score >= self.active_threshold:
            return "Active", max_score
        if max_cat == "Subtle" and max_score >= self.subtle_threshold:
            return "Subtle", max_score

        # 其余情况一律视为 Ignore，避免“话痨”
        return "Ignore", max_score


