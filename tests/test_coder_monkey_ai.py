"""Coder_monkey_AI 单元测试 + 高考模拟评测。"""

import math
import unittest

from coder_monkey_ai import CoderMonkeyAI, MathEngine
from coder_monkey_ai.reasoning import ReasoningTrace, StepKind


class TestMathEngine(unittest.TestCase):
    def setUp(self):
        self.e = MathEngine()

    # 方程
    def test_solve_quadratic(self):
        self.assertEqual(self.e.solve_equation("x^2-5*x+6=0"), ["2", "3"])

    def test_numeric_root(self):
        r = self.e.numeric_root(lambda x: x ** 2 - 2, 1, 2)
        self.assertAlmostEqual(r, math.sqrt(2), places=8)

    # 二次函数
    def test_quadratic_info(self):
        info = self.e.quadratic_info(1, -5, 6)
        self.assertEqual(info["roots"], ("2", "3"))
        self.assertEqual(info["vertex"], ("2.5", "-0.25"))
        self.assertEqual(info["vieta"]["x1+x2"], "5")

    # 导数 / 积分
    def test_derivative(self):
        self.assertEqual(self.e.derivative("x^3"), "3*x**2")
        self.assertIn("cos", self.e.derivative("sin(x)"))

    def test_integral(self):
        self.assertEqual(self.e.integral("x^2", lo=0, hi=3), "9")

    def test_extrema(self):
        ex = self.e.extrema("x^3-3*x")["critical_points"]
        self.assertEqual({p["type"] for p in ex}, {"maximum", "minimum"})

    def test_tangent(self):
        self.assertIn("y = 2", self.e.tangent_line("x^2", 1))

    # 数列
    def test_sequences(self):
        self.assertEqual(self.e.arithmetic_seq(2, 3, 10)["S_n"], 155)
        self.assertEqual(self.e.geometric_seq(1, 2, 10)["S_n"], 1023)

    # 三角
    def test_triangle_sas(self):
        r = self.e.solve_triangle(b=3, c=4, A=90)
        self.assertEqual(r["a"], "5")
        self.assertEqual(r["area"], "6")

    def test_trig_exact(self):
        self.assertEqual(self.e.trig_exact(30)["sin"], "1/2")

    # 解析几何
    def test_ellipse(self):
        self.assertEqual(self.e.ellipse(5, 3)["eccentricity"], "0.8")

    # 立体
    def test_sphere(self):
        self.assertAlmostEqual(self.e.solid_volume("sphere", r=3),
                             4 / 3 * math.pi * 27, places=6)

    # 概率统计
    def test_comb(self):
        self.assertEqual(self.e.comb_perm(10, 3)["C(n,m)"], 120)

    def test_stats(self):
        s = self.e.stats([1, 2, 3, 4, 5])
        self.assertEqual(s["mean"], 3)
        self.assertEqual(s["variance"], 2)

    def test_binomial(self):
        self.assertAlmostEqual(self.e.binomial(10, 3, 0.5),
                              math.comb(10, 3) * 0.5 ** 10, places=10)


class TestModelQA(unittest.TestCase):
    """模拟高考试卷片段的端到端问答评测。"""

    def setUp(self):
        self.ai = CoderMonkeyAI()

    def test_greeting_and_help(self):
        self.assertIn("Coder_monkey_AI", self.ai.ask("你好"))
        self.assertIn("能力清单", self.ai.ask("帮助"))

    def test_calc(self):
        self.assertIn("1036", self.ai.ask("计算 2^10 + sqrt(144)"))

    def test_quadratic_qa(self):
        ans = self.ai.ask("分析二次函数 x^2 -5x +6 = 0")
        self.assertIn("x₁ = 2", ans)
        self.assertIn("韦达定理", ans)

    def test_inequality_qa(self):
        ans = self.ai.ask("解不等式 x^2-3*x+2 > 0")
        self.assertIn("Interval", ans)

    def test_derivative_qa(self):
        self.assertIn("3*x**2", self.ai.ask("求导 x^3+2*x"))

    def test_seq_qa(self):
        self.assertIn("155", self.ai.ask("等差数列 a1=2 d=3 n=10"))

    def test_conic_qa(self):
        self.assertIn("0.8", self.ai.ask("椭圆 a=5 b=3 的焦点和离心率"))

    def test_formula_kb(self):
        self.assertIn("Δ = b²", self.ai.ask("查询公式 判别式"))

    def test_dialog_memory(self):
        self.ai.ask("计算 1+1")
        hist = self.ai.memory.last(2)
        self.assertEqual(hist[0]["role"], "user")
        self.assertEqual(hist[-1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestReasoning(unittest.TestCase):
    """思考链（CoT）能力测试"""

    def setUp(self):
        self.ai = CoderMonkeyAI()

    def test_think_returns_trace(self):
        ans, tr = self.ai.think("求 x^2-5x+6=0 的根")
        self.assertTrue(ans)
        self.assertGreaterEqual(len(tr.steps), 4)
        kinds = [s.kind for s in tr.steps]
        self.assertIn(StepKind.UNDERSTAND, kinds)
        self.assertIn(StepKind.CONCLUDE, kinds)

    def test_ask_with_cot_prefix(self):
        out = self.ai.ask("思考: 求 x^3-3*x 的极值")
        self.assertIn("思考过程", out)
        self.assertIn("解答", out)

    def test_verify_backtrack(self):
        tr = ReasoningTrace("坏题")
        ok = tr.verify(lambda: False, "必然失败的检查")
        self.assertFalse(ok)
        self.assertEqual(tr.backtracks, 1)
        self.assertIn(StepKind.BACKTRACK, [s.kind for s in tr.steps])

    def test_max_steps_guard(self):
        tr = ReasoningTrace("超长")
        tr.max_steps = 3
        for i in range(3):
            tr.think(StepKind.DERIVE, f"step{i}")
        with self.assertRaises(RuntimeError):
            tr.think(StepKind.DERIVE, "overflow")

    def test_render_contains_confidence(self):
        _, tr = self.ai.think("等比数列 a1=2 q=3 n=5")
        text = tr.render()
        self.assertIn("综合置信度", text)
        self.assertIn("共", text)
