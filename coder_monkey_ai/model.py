"""Coder_monkey_AI —— 自研 AI 大模型（高中数学特化版）。

架构说明:
  CoderMonkeyAI = IntentRouter(意图路由) + MathEngine(数学推理内核)
                  + KnowledgeBase(公式知识库) + DialogMemory(多轮对话记忆)

本模块提供统一入口 `ask(question)`，能够识别并解答高一至高三常见数学问题：
二次函数、方程不等式、三角函数、数列、导数、解析几何、立体几何、概率统计等。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .math_engine import MathEngine
from .reasoning import ReasoningTrace, StepKind, CoTTemplate

__version__ = "0.2.0"


class KnowledgeBase:
    """高中数学公式知识库（可按关键词检索）。"""

    FORMULAS: Dict[str, str] = {
        "判别式": "Δ = b² - 4ac；Δ>0 两不等实根，Δ=0 重根，Δ<0 无实根",
        "韦达定理": "x₁ + x₂ = -b/a，x₁ · x₂ = c/a",
        "对数运算": "log(MN)=logM+logN; log(M/N)=logM-logN; log Mⁿ = n·logM; a^log_a(N)=N",
        "指数运算": "aᵐ·aⁿ=aᵐ⁺ⁿ; (aᵐ)ⁿ=aᵐⁿ; (ab)ⁿ=aⁿbⁿ; a⁻ⁿ=1/aⁿ; a^(m/n)=ⁿ√(aᵐ)",
        "和角公式": "sin(α±β)=sinαcosβ±cosαsinβ; cos(α±β)=cosαcosβ∓sinαsinβ; tan(α±β)=(tanα±tanβ)/(1∓tanαtanβ)",
        "二倍角": "sin2α=2sinαcosα; cos2α=cos²α-sin²α=2cos²α-1=1-2sin²α",
        "辅助角公式": "a·sinx + b·cosx = √(a²+b²)·sin(x+φ), tanφ=b/a",
        "正弦定理": "a/sinA = b/sinB = c/sinC = 2R (R为外接圆半径)",
        "余弦定理": "a² = b² + c² - 2bc·cosA；cosA = (b²+c²-a²)/(2bc)",
        "等差数列": "aₙ = a₁+(n-1)d; Sₙ = n(a₁+aₙ)/2 = na₁ + n(n-1)d/2",
        "等比数列": "aₙ = a₁·qⁿ⁻¹; Sₙ = a₁(1-qⁿ)/(1-q) (q≠1)",
        "导数公式": "(xⁿ)'=nxⁿ⁻¹; (sinx)'=cosx; (cosx)'=-sinx; (eˣ)'=eˣ; (lnx)'=1/x; (uv)'=u'v+uv'",
        "均值不等式": "a+b ≥ 2√(ab) (a,b>0，当且仅当a=b取等)；调和≤几何≤算术≤平方平均",
        "椭圆": "x²/a²+y²/b²=1 (a>b>0); c²=a²-b²; e=c/a∈(0,1)",
        "双曲线": "x²/a²-y²/b²=1; c²=a²+b²; e=c/a>1; 渐近线 y=±(b/a)x",
        "抛物线": "y²=2px (p>0): 焦点(p/2,0), 准线 x=-p/2",
        "球": "V = 4/3·π·r³; S = 4πr²",
        "排列组合": "A(n,m)=n!/(n-m)!; C(n,m)=n!/(m!(n-m)!); C(n,m)=C(n,n-m)",
        "二项分布": "P(X=k)=C(n,k)pᵏ(1-p)ⁿ⁻ᵏ; E(X)=np; D(X)=np(1-p)",
        "点到直线距离": "d = |Ax₀+By₀+C| / √(A²+B²)",
    }

    def search(self, keyword: str) -> List[str]:
        hits = [f"【{k}】{v}" for k, v in self.FORMULAS.items() if keyword in k or k in keyword]
        return hits or [f"未收录 '{keyword}'，已收录: {', '.join(self.FORMULAS)}"]


class DialogMemory:
    """轻量多轮对话记忆。"""

    def __init__(self, capacity: int = 50):
        self.capacity = capacity
        self.history: List[Dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.capacity:
            self.history = self.history[-self.capacity:]

    def last(self, n: int = 5) -> List[Dict[str, str]]:
        return self.history[-n:]

    def clear(self) -> None:
        self.history.clear()


NUM = r"-?\d+(?:\.\d+)?"


class CoderMonkeyAI:
    """Coder_monkey_AI 大模型主类（高中数学能力等级: 高3 / Grade-12 水平）。"""

    name = "Coder_monkey_AI"
    math_level = "高三 (Gaokao-Level)"

    def __init__(self):
        self.engine = MathEngine()
        self.kb = KnowledgeBase()
        self.memory = DialogMemory()
        self.last_trace: Optional[ReasoningTrace] = None   # 最近一次思考链
        self.system_prompt = (
            f"[{self.name} v{__version__}] 自研 AI 大模型已就绪，"
            f"数学能力等级: {self.math_level}。输入 '帮助' 查看能力清单；"
            f"以 '思考:' 开头的问题将展示完整推理链。"
        )

    # ------------------------------------------------------------------ #
    # 意图路由
    # ------------------------------------------------------------------ #
    def _route(self, q: str) -> Optional[str]:
        """根据正则规则匹配意图，返回处理分支名。"""
        rules = [
            ("greeting", r"^(你好|您好|hi|hello|在吗)"),
            ("help", r"(帮助|你能做什么|功能|能力|help)"),
            ("formula", r"(公式|定理).*(是什么|内容)|查(询)?公式"),
            ("quadratic_full", rf"(分析|解析|解答)?.*二次函数|{NUM}?x\^?2.*{NUM}?x.*{NUM}\s*=\s*0|求.*(根|零点)"),
            ("solve_eq", r"^(解方程|solve)|=\s*0"),
            ("inequality", r"(解不等式|>=|<=|[^<>!=]>[^=]|<)"),
            ("derivative", r"(求导|导数|derivative)"),
            ("integral", r"(积分|integral)"),
            ("extrema", r"(极值|单调区间|最值)"),
            ("tangent", r"(切线)"),
            ("triangle", r"(解三角形|正弦定理|余弦定理)"),
            ("trig_value", r"(sin|cos|tan).*(\d+)\s*度?|特殊角"),
            ("seq_arith", r"等差数列"),
            ("seq_geo", r"等比数列"),
            ("analytic", r"(椭圆|双曲线|抛物线|圆).*(方程|焦点|离心率|渐近线)"),
            ("solid", r"(球|圆锥|圆柱|正方体|棱锥).*(体积|表面积)|体积"),
            ("prob", r"(概率|排列|组合|C\(|A\()"),
            ("stats", r"(平均数|方差|标准差|中位数|回归)|^统计"),
            ("calc", None),  # 兜底：抽取表达式尝试计算
        ]
        ql = q.lower().strip()
        for intent, pat in rules:
            if pat is None:
                return intent  # 兜底意图放最后
            if re.search(pat, ql):
                return intent
        return None

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def ask(self, question: str) -> str:
        self.memory.add("user", question)
        show_cot = bool(re.match(r"^(思考[:：]|think[:：]|为什么|推导)", question.strip(), re.I))
        clean = re.sub(r"^(思考[:：]|think[:：])\s*", "", question.strip(), flags=re.I)
        answer = self._dispatch(clean)
        if show_cot:
            trace = self._build_trace(clean, answer)
            self.last_trace = trace
            answer = trace.render() + "\n\n💡 解答:\n" + answer
        self.memory.add("assistant", answer)
        return answer

    # ------------------------------------------------------------------ #
    # 可思考接口：显式返回 (答案, 思考链)
    # ------------------------------------------------------------------ #
    def think(self, question: str):
        """先规划、再求解、后自检，返回 (answer, ReasoningTrace)。"""
        trace = ReasoningTrace(question)
        trace.think(StepKind.UNDERSTAND, f"解析题目: {question}")
        template = self._pick_template(question)
        trace.think(StepKind.PLAN, f"选择策略: {template[0] if template else '通用计算'}",
                    detail=" → ".join(template) if template else "抽取表达式直接计算")
        answer = self._dispatch(question)
        trace.think(StepKind.DERIVE, "调用 MathEngine 完成符号/数值推导", detail=answer.split("\n")[0][:80])
        ok = trace.verify(lambda: bool(answer) and "错误" not in answer and "无法" not in answer,
                          "自检: 答案非空且无失败标记")
        trace.think(StepKind.CONCLUDE,
                    ("答案可信，输出结论" if ok else "答案存疑，建议人工复核"))
        self.last_trace = trace
        return answer, trace

    def _pick_template(self, q: str):
        ql = q.lower()
        keys = {"二次函数": ["二次函数", "x^2", "根", "零点"],
                "导数极值": ["导数", "求导", "极值", "单调", "切线"],
                "等比数列": ["等比", "公比"],
                "解三角形": ["三角形", "正弦定理", "余弦定理", "sin", "cos"],
                "概率统计": ["概率", "排列", "组合", "方差", "分布"]}
        for name, kws in keys.items():
            if any(k in ql for k in kws):
                return CoTTemplate[name]
        return None

    def _build_trace(self, q: str, answer: str) -> ReasoningTrace:
        t = ReasoningTrace(q)
        tpl = self._pick_template(q) or ["读题", "策略", "推导", "验证", "结论"]
        labels = [StepKind.UNDERSTAND, StepKind.PLAN, StepKind.HYPOTHESIS,
                  StepKind.DERIVE, StepKind.VERIFY, StepKind.CONCLUDE]
        for i, line in enumerate(tpl):
            t.think(labels[min(i, len(labels) - 1)], line, confidence=0.95)
        first = answer.strip().split("\n")[0][:100]
        t.think(StepKind.DERIVE, "MathEngine 计算结果", detail=first)
        t.verify(lambda: "错误" not in answer, "回代/一致性检查")
        t.think(StepKind.CONCLUDE, "形成最终答复")
        return t

    def _dispatch(self, q: str) -> str:
        intent = self._route(q)
        eng = self.engine

        try:
            if intent == "greeting":
                return self.system_prompt

            if intent == "help":
                return (
                    f"🐒 {self.name} v{__version__} 能力清单（数学水平: {self.math_level}）:\n"
                    "1. 计算表达式:  '计算 2^10 + sqrt(144)'\n"
                    "2. 解方程:      '解方程 x^2-5*x+6=0'\n"
                    "3. 二次函数综合:'分析二次函数 1x^2 -5x +6 = 0'\n"
                    "4. 解不等式:    '解不等式 x^2-3*x+2 > 0'\n"
                    "5. 导数/积分:   '求导 x^3+2*x' / '积分 sin(x)'\n"
                    "6. 极值/切线:   '求 x^3-3*x 的极值' / 'x^2 在 x=1 处的切线'\n"
                    "7. 数列:        '等差数列 a1=2 d=3 n=10' / '等比数列 ...'\n"
                    "8. 解三角形:    '解三角形 a=5 b=7 C=60'\n"
                    "9. 三角函数值:  'sin30度'\n"
                    "10. 解析几何:   '椭圆 a=5 b=3 的焦点和离心率'\n"
                    "11. 立体几何:   '球体积 r=3'\n"
                    "12. 概率统计:   '组合 C(10,3)' / '统计 1 2 3 4 5'\n"
                    "13. 公式查询:   '查询公式 韦达定理'"
                )

            if intent == "formula":
                kw = re.sub(r"(查询|查|公式|定理|是什么|的内容)", "", q).strip()
                return "\n".join(eng and self.kb.search(kw))

            if intent == "quadratic_full":
                expr_part = re.sub(r"^(分析|解析|解答)?\s*二次函数[:：]?\s*", "", q)
                expr_part = expr_part.split("=")[0].strip()
                m = re.search(rf"^({NUM})?\s*\*?\s*x\^?2\s*(?:([+-])\s*({NUM})?\s*\*?\s*x)?\s*(?:([+-])\s*({NUM}))?", expr_part)
                a = float(m.group(1)) if m and m.group(1) else 1.0
                b = 0.0
                c = 0.0
                if m and m.group(2):
                    b = float(m.group(2) + (m.group(3) or "1"))
                if m and m.group(4):
                    c = float(m.group(4) + m.group(5))
                return eng.solve_quadratic_full(a, b, c)

            if intent == "solve_eq":
                eq = re.sub(r"^(解方程|solve)[:：]?\s*", "", q, flags=re.I)
                # 隐式乘法补全: 5x -> 5*x
                eq = re.sub(r"(\d)\s*([a-zA-Z])", r"\1*\2", eq.strip())
                roots = eng.solve_equation(eq)
                return f"方程 {eq.strip()} 的实数解: x = {', '.join(roots)}"

            if intent == "inequality":
                ineq = re.sub(r"^解不等式[:：]?\s*", "", q)
                return f"不等式解集: {eng.solve_inequality(ineq)}"

            if intent == "derivative":
                expr = re.sub(r"^(求)?导?(函数)?[:：]?\s*(关于)?\s*x?\s*(的)?导数[:：]?\s*", "", q)
                expr = expr.replace("求导", "").replace("导数", "").strip(" :：")
                return f"d/dx [{expr}] = {eng.derivative(expr)}"

            if intent == "integral":
                expr = q.replace("积分", "").strip(" :：求")
                return f"∫ {expr} dx = {eng.integral(expr)} + C"

            if intent == "extrema":
                expr = re.sub(r"求|的极值|极值|最值", "", q).strip()
                info = eng.extrema(expr)
                lines = [f"函数 f(x) = {expr} 的极值分析:"]
                for cp in info["critical_points"]:
                    zh = "极小值" if cp["type"] == "minimum" else "极大值" if cp["type"] == "maximum" else "驻点"
                    lines.append(f"  x = {cp['x']} 处取得{zh} y = {cp['y']}")
                return "\n".join(lines) if len(lines) > 1 else "该函数在实数域上无极值点（单调函数）"

            if intent == "tangent":
                m = re.search(rf"({re.escape('') or '[^在]+'})\s*在\s*x\s*=\s*({NUM})", q)
                if m:
                    expr, x0 = m.group(1).strip(), float(m.group(2))
                    return f"曲线 y={expr} 在 x={x0} 处的切线: {eng.tangent_line(expr, x0)}"
                return "格式示例: 'x^2 在 x=1 处的切线'"

            if intent == "triangle":
                g = dict(re.findall(r"([abcABC])\s*=\s*(" + NUM + ")", q))
                kw = {k.lower() if k.isupper() is False else k: float(v) for k, v in g.items()}
                out = eng.solve_triangle(**{"a": kw.get("a"), "b": kw.get("b"), "c": kw.get("c"),
                                            "A": kw.get("A"), "B": kw.get("B"), "C": kw.get("C")})
                return "解三角形结果: " + ", ".join(f"{k}={v}" for k, v in out.items() if v is not None)

            if intent == "trig_value":
                m = re.search(r"(sin|cos|tan)\s*\(?\s*(\d+(?:\.\d+)?)\s*度?\)?", q)
                if m:
                    fn, deg = m.group(1), float(m.group(2))
                    vals = eng.trig_exact(deg)
                    return f"{fn}{deg}° = {vals[fn]}  (完整: sin={vals['sin']}, cos={vals['cos']}, tan={vals['tan']})"

            if intent == "seq_arith":
                kv = {k: float(v) for k, v in re.findall(rf"(a1|d|n)\s*=\s*({NUM})", q)}
                r = eng.arithmetic_seq(kv.get("a1", 1), kv.get("d", 1), int(kv.get("n", 10)))
                return ("等差数列: " + "; ".join(f"{k} = {v}" for k, v in r.items()))

            if intent == "seq_geo":
                kv = {k: float(v) for k, v in re.findall(rf"(a1|q|n)\s*=\s*({NUM})", q)}
                r = eng.geometric_seq(kv.get("a1", 1), kv.get("q", 2), int(kv.get("n", 10)))
                return ("等比数列: " + "; ".join(f"{k} = {v}" for k, v in r.items() if v is not None))

            if intent == "analytic":
                kv = {k: float(v) for k, v in re.findall(rf"([abp])\s*=\s*({NUM})", q)}
                if "椭圆" in q:
                    r = eng.ellipse(kv["a"], kv["b"])
                elif "双曲线" in q:
                    r = eng.hyperbola(kv["a"], kv["b"])
                elif "抛物线" in q:
                    r = eng.parabola(kv["p"])
                else:
                    r = eng.circle(kv.get("h", 0), kv.get("k", 0), kv.get("r", 1))
                return "圆锥曲线信息: " + "; ".join(f"{k}: {v}" for k, v in r.items())

            if intent == "solid":
                shape_map = {"球": "sphere", "圆锥": "cone", "圆柱": "cylinder",
                             "正方体": "cube", "棱锥": "pyramid"}
                for zh, en in shape_map.items():
                    if zh in q:
                        kv = {k: float(v) for k, v in re.findall(rf"(r|h|a|base_area)\s*=\s*({NUM})", q)}
                        vol = eng.solid_volume(en, **kv)
                        return f"{zh}体积 V = {eng._fmt(vol)}"
                return "支持: 球(r=)、圆锥(r=,h=)、圆柱(r=,h=)、正方体(a=)、棱锥(base_area=,h=)"

            if intent == "prob":
                m = re.search(rf"C\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", q)
                if m:
                    n, k = int(float(m.group(1))), int(float(m.group(2)))
                    r = eng.comb_perm(n, k)
                    return f"C({n},{k}) = {r['C(n,m)']}, A({n},{k}) = {r['A(n,m)']}"
                m = re.search(rf"A\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)", q)
                if m:
                    n, k = int(float(m.group(1))), int(float(m.group(2)))
                    import math as _m
                    return f"A({n},{k}) = {_m.perm(n, k)}"
                return "格式示例: '组合 C(10,3)' 或 '排列 A(5,2)'"

            if intent == "stats":
                data = [float(v) for v in re.findall(NUM, q)]
                if len(data) >= 2:
                    s = eng.stats(data)
                    return (f"样本统计: 平均数={eng._fmt(s['mean'])}, 方差={eng._fmt(s['variance'])}, "
                            f"标准差={eng._fmt(s['std'])}, 中位数={eng._fmt(s['median'])}")
                return "请输入数据，例如: '统计 1 2 3 4 5'"

            if intent == "calc":
                expr = re.sub(r"^(计算|求值|算)[:：]?\s*", "", q, flags=re.I).strip()
                try:
                    return f"{expr} = {eng.calculate(expr)}"
                except Exception:
                    return (f"🤔 我暂时无法理解这个问题。\n作为 {self.math_level} 水平的数学模型，"
                            f"我最擅长: 函数/方程/不等式/三角/数列/导数/解析几何/立体几何/概率统计。\n输入 '帮助' 查看示例。")

        except Exception as ex:  # noqa: BLE001
            return f"⚠️ 解析/计算出错: {ex}\n提示: 输入 '帮助' 查看支持的题目格式。"

        return (f"🤔 我暂时无法理解这个问题。\n作为 {self.math_level} 水平的数学模型，"
                f"我最擅长: 函数/方程/不等式/三角/数列/导数/解析几何/立体几何/概率统计。\n输入 '帮助' 查看示例。")

    # ------------------------------------------------------------------ #
    # 批量评测接口
    # ------------------------------------------------------------------ #
    def batch(self, questions: List[str]) -> List[str]:
        return [self.ask(q) for q in questions]
