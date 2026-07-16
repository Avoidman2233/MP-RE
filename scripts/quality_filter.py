#!/usr/bin/env python3
"""描述后处理：去重、验证、伪影检测。

用法:
    from scripts.quality_filter import DescriptionFilter

    filter = DescriptionFilter()
    clean_descs = filter.filter(descriptions, class_name="737-200")
"""

import re
from typing import Optional

# ── 已知的生成伪影模式 ──
ARTIFACT_PATTERNS = [
    # 模型拒绝/能力提示
    r"(?i)\b(as an ai|as a language model|i cannot|i can't|i don't)\b",
    # 输出框架泄露
    r"(?i)\b(here are|here is|here's)\b.{0,30}(ways|steps|descriptions|examples)",
    r"(?i)\b(sure[,.!]|certainly[,.!]|of course[,.!])\b.{0,20}\b(i'?ll|i will|let me)",
    r"(?i)\b(i hope|i trust|i'm not sure what you|your question)",
    # 格式污染
    r"(?i)^\d+[\.\)]\s",  # "1. " "2) " 编号
    r"(?i)\b(following|below|above)\b.{0,30}\b(description|sentence|text)",
    r"(?i)\[as an ai\].*",
    # 非视觉内容
    r"(?i)\b(introduced in|first flown|manufactured by|designed by|produced by)\b",
    r"(?i)\b(originated|invented|established|founded|developed)\b",
    r"(?i)\b(popular in|cultural|traditional|historical|ancient)\b",
    # 自我参照
    r"(?i)\b(in this (photo|image|picture)|the (photo|image|picture) shows|captured here)",
]

# ── 最小描述质量 ──
MIN_CHARS = 15
MIN_WORDS = 4
MAX_WORDS = 65  # 对应 CLIP ~77 token 限制


def estimate_clip_tokens(text: str) -> int:
    """粗糙估算 CLIP token 数（基于词数+2）。"""
    return len(text.split()) + 2


def count_visual_words(text: str) -> int:
    """计算描述中视觉相关词的数量。

    用于粗略估计视觉锚定度，不作为硬过滤条件。
    """
    visual_pattern = re.compile(
        r'\b(?:shape|color|texture|pattern|round|square|flat|curved|'
        r'smooth|rough|striped|spotted|dark|light|bright|pale|'
        r'red|blue|green|yellow|white|black|brown|gray|silver|gold|'
        r'small|large|narrow|wide|long|short|tall|thick|thin|'
        r'top|bottom|side|front|back|upper|lower|edge|'
        r'head|tail|wing|leg|eye|nose|mouth|ear|neck|body|'
        r'petal|leaf|stem|wheel|door|window|roof|engine|'
        r'visible|appears|seen|looks|noticeable|distinct)\b',
        re.IGNORECASE
    )
    return len(visual_pattern.findall(text))


class DescriptionFilter:
    """后处理过滤管道。"""

    def __init__(self, min_chars: int = MIN_CHARS, min_words: int = MIN_WORDS,
                 max_words: int = MAX_WORDS):
        self.min_chars = min_chars
        self.min_words = min_words
        self.max_words = max_words

        # 编译伪影正则
        self._patterns = [re.compile(p) for p in ARTIFACT_PATTERNS]

        # 统计
        self.stats = {
            "total_input": 0,
            "too_short": 0,
            "too_long": 0,
            "artifact": 0,
            "duplicate": 0,
            "total_output": 0,
        }

    def has_artifact(self, text: str) -> tuple[bool, Optional[str]]:
        """检测文本是否包含生成伪影。

        Returns:
            (has_artifact, matched_pattern_or_None)
        """
        for pattern in self._patterns:
            m = pattern.search(text)
            if m:
                return True, m.group(0)
        return False, None

    def deduplicate(self, descriptions: list[str],
                    threshold: float = 0.90) -> list[str]:
        """去除近似重复的描述（基于字符级相似度）。

        使用简单的 Jaccard 字符 n-gram 相似度，零依赖。
        """
        if len(descriptions) <= 1:
            return descriptions

        def char_ngrams(s: str, n: int = 4) -> set:
            s = s.lower().strip()
            return {s[i:i+n] for i in range(len(s) - n + 1)}

        def jaccard_sim(a: str, b: str) -> float:
            ng_a = char_ngrams(a)
            ng_b = char_ngrams(b)
            if not ng_a or not ng_b:
                return 0.0
            return len(ng_a & ng_b) / len(ng_a | ng_b)

        kept = []
        for desc in descriptions:
            is_dup = False
            for existing in kept:
                if jaccard_sim(desc, existing) > threshold:
                    is_dup = True
                    self.stats["duplicate"] += 1
                    break
            if not is_dup:
                kept.append(desc)
        return kept

    def clean_text(self, text: str) -> str:
        """清洗单条描述文本。

        - 去除首尾空白
        - 去除方面标签前缀如 "[shape] "
        - 确保以大写字母开头
        """
        text = text.strip()
        # 去除方面标签前缀
        text = re.sub(r'^\[([a-z_]+)\]\s*', '', text, flags=re.IGNORECASE)
        # 去除引号包裹
        text = text.strip('"\'')
        # 去除编号前缀
        text = re.sub(r'^\d+[\.\)]\s*', '', text)
        text = text.strip()
        # 首字母大写
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        return text

    def filter(self, descriptions: list[str],
               class_name: str = "unknown") -> list[str]:
        """完整过滤管道。

        Args:
            descriptions: 原始描述列表
            class_name: 类名（仅用于日志）

        Returns:
            过滤后的描述列表
        """
        self.stats["total_input"] += len(descriptions)
        kept = []

        for desc in descriptions:
            # 清洗
            desc = self.clean_text(desc)

            # 1. 长度检查
            if len(desc) < self.min_chars:
                self.stats["too_short"] += 1
                continue
            words = len(desc.split())
            if words < self.min_words:
                self.stats["too_short"] += 1
                continue
            if words > self.max_words:
                self.stats["too_long"] += 1
                # 不跳过——CLIP会自动截断
                # 但截断长句到 ~65 词
                desc = " ".join(desc.split()[:self.max_words])

            # 2. 伪影检测
            has_art, pattern = self.has_artifact(desc)
            if has_art:
                self.stats["artifact"] += 1
                continue

            kept.append(desc)

        # 3. 去重
        kept = self.deduplicate(kept)
        # 再次去重（精确匹配——deduplicate只做近似）
        seen = set()
        deduped = []
        for d in kept:
            key = d.lower().strip()
            if key not in seen:
                seen.add(key)
                deduped.append(d)
            else:
                self.stats["duplicate"] += 1

        self.stats["total_output"] += len(deduped)
        return deduped

    def filter_with_diversity(self, descriptions: list[str],
                              class_name: str = "unknown",
                              target_count: int = 20) -> list[str]:
        """过滤并确保类内多样性。

        优先保留足够多样化的描述以达到 target_count。
        如果过滤后少于 target_count，返回所有可用描述。

        Args:
            descriptions: 原始描述列表
            class_name: 类名
            target_count: 目标描述数

        Returns:
            多样化过滤后的描述列表（≤ target_count）
        """
        # 先跑基础过滤
        clean = self.filter(descriptions, class_name)

        if len(clean) <= target_count:
            return clean

        # 多样化采样：贪心选择——每次选与已选集合最不相似的
        if len(clean) <= 1:
            return clean

        def text_similarity(a: str, b: str) -> float:
            """快速的词级 Jaccard 相似度。"""
            words_a = set(a.lower().split())
            words_b = set(b.lower().split())
            if not words_a or not words_b:
                return 0.0
            return len(words_a & words_b) / len(words_a | words_b)

        # 初始化：选择第一条
        selected = [clean[0]]
        remaining = clean[1:]

        while len(selected) < target_count and remaining:
            # 选择与已选集合平均相似度最低的
            best_idx = 0
            best_score = float('inf')
            for i, desc in enumerate(remaining):
                avg_sim = sum(text_similarity(desc, s) for s in selected) / len(selected)
                if avg_sim < best_score:
                    best_score = avg_sim
                    best_idx = i
            selected.append(remaining.pop(best_idx))

        return selected

    def get_stats(self) -> dict:
        """获取过滤统计。"""
        return dict(self.stats)

    def reset_stats(self):
        """重置统计。"""
        for k in self.stats:
            self.stats[k] = 0
