"""
Coder_monkey_AI 思考链引擎 (Chain-of-Thought Reasoning Engine)

让模型"先想后答"：每一步推理显式展开，可追溯、可验证。
- ThoughtStep: 单步思考记录（假设/推导/验证/结论）
- ReasoningTrace: 完整思考链，支持步骤计数与自检
- CoTTemplate: 高三数学典型题型的分步思考模板
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Callable


class StepKind(str, Enum):
    """思考步骤类型"""
    UNDERSTAND = "理解题意"      # 提取已知条件与目标
    PLAN = "制定策略"            # 选择方法（公式/定理/算法）
    HYPOTHESIS = "提出假设"      # 猜想中间结论
    DERIVE = "推导计算"          # 符号/数值推导
    VERIFY = "验证检查"          # 回代、量纲、边界检验
    BACKTRACK = "回溯修正"       # 验证失败时换路径
    CONCLUDE = "得出结论"        # 给出最终答案


@dataclass
class ThoughtStep:
    """一步思考"""
    kind: StepKind
    content: str
    detail: str = ""
    confidence: float = 1.0          # 该步置信度 [0,1]
    verified: Optional[bool] = None  # 仅 VERIFY 步填充
    children: List["ThoughtStep"] = field(default_factory=list)  # 子推理分支

    def render(self, depth: int = 0) -> str:
        pad = "  " * depth
        mark = {True: "✓", False: "✗", None: "•"}[self.verified]
        line = f"{pad}[{self.kind.value}] {mark} {self.content}"
        if self.detail:
            line += f"\n{pad}  └─ {self.detail}"
        lines = [line] + [c.render(depth + 1) for c in self.children]
        return "\n".join(lines)


class ReasoningTrace:
    """思考链容器：记录、自检、渲染"""

    def __init__(self, problem: str):
        self.problem = problem
        self.steps: List[ThoughtStep] = []
        self.max_steps = 32          # 防止无限自我怀疑
        self._backtrack_count = 0

    # ---------- 记录 ----------
    def think(self, kind: StepKind, content: str, detail: str = "",
              confidence: float = 1.0) -> ThoughtStep:
        if len(self.steps) >= self.max_steps:
            raise RuntimeError("思考步数超限，请拆分问题")
        step = ThoughtStep(kind, content, detail, confidence)
        self.steps.append(step)
        return step

    def verify(self, check: Callable[[], bool], desc: str) -> bool:
        """执行一次自检；失败则自动插入回溯步骤"""
        ok = check()
        s = self.think(StepKind.VERIFY, desc, f"结果: {'通过' if ok else '不通过'}")
        s.verified = ok
        if not ok:
            self._backtrack_count += 1
            self.think(StepKind.BACKTRACK,
                       f"第 {self._backtrack_count} 次回溯：放弃当前路径，重新选择策略")
        return ok

    @property
    def backtracks(self) -> int:
        return self._backtrack_count

    def overall_confidence(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.confidence for s in self.steps) / len(self.steps)

    def render(self) -> str:
        head = f"🐒 思考过程 —— {self.problem}\n" + "=" * 46
        body = "\n".join(s.render() for s in self.steps)
        tail = ("=" * 46 +
                f"\n共 {len(self.steps)} 步 | 回溯 {self.backtracks} 次 | "
                f"综合置信度 {self.overall_confidence():.0%}")
        return f"{head}\n{body}\n{tail}"


# ======================================================================
# 高三数学分步思考模板：每类题型给出"应该想什么"的骨架
# ======================================================================
CoTTemplate = {
    "二次函数": [
        "读题：确认 a、b、c 与开口方向",
        "策略：判别式 Δ=b²-4ac 判断根的情况",
        "推导：求根公式或因式分解",
        "验证：韦达定理 x₁+x₂=-b/a, x₁x₂=c/a 回代",
        "结论：写出根/顶点/对称轴",
    ],
    "导数极值": [
        "读题：确定定义域",
        "策略：f'(x)=0 求驻点",
        "推导：解方程并列表分析单调性",
        "验证：二阶导或左右导号判定极大/极小",
        "结论：给出极值点与极值",
    ],
    "等比数列": [
        "读题：识别 a₁ 与公比 q",
        "策略：aₙ=a₁qⁿ⁻¹；Sₙ=a₁(1-qⁿ)/(1-q)",
        "推导：代入求解",
        "验证：用 S₂ 或相邻项比值抽查",
        "结论：输出通项/前 n 项和",
    ],
    "解三角形": [
        "读题：整理已知边角（SSA/SAS/ASA/SSS）",
        "策略：正弦定理 a/sinA=b/sinB=c/sinC 或余弦定理",
        "推导：注意 SSA 情形可能两解",
        "验证：内角和=180°、大边对大角",
        "结论：给出未知边角",
    ],
    "概率统计": [
        "读题：判断古典概型/独立重复/超几何",
        "策略：P(A)=m/n 或二项分布 C(n,k)pᵏ(1-p)ⁿ⁻ᵏ",
        "推导：组合数计算",
        "验证：所有概率之和=1",
        "结论：输出概率/期望/方差",
    ],
}
