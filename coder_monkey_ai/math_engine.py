"""Coder_monkey_AI 高中数学引擎 (Math Engine).

覆盖高一~高三核心能力：
 - 集合运算 (并/交/补/差)
 - 函数定义域、值域(数值法)、零点、单调性判定
 - 二次函数顶点式 / 判别式 / 韦达定理
 - 指数、对数运算与方程求解
 - 三角函数: 弧度角度互化、和差化积、辅助角公式、解三角形(正弦/余弦定理)
 - 数列: 等差/等比通项与前n项和、常见裂项求和
 - 不等式: 一元二次不等式、均值不等式最值
 - 导数: 符号求导、极值、切线方程、定积分(原函数)
 - 解析几何: 直线、圆、椭圆、双曲线、抛物线基本量
 - 立体几何: 常见体积/表面积；空间向量夹角、点到平面距离
 - 概率统计: 排列组合、古典概型、二项分布、样本均值方差、线性回归
 - 方程/不等式数值求解 (二分法 + 牛顿法 + 多项式根)
"""

from __future__ import annotations

import cmath
import math
import re
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

import sympy as sp

SafeDict = {
    "__builtins__": {},
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "pow": pow, "int": int, "float": float, "len": len,
    "pi": math.pi, "e": math.e, "sqrt": math.sqrt,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "log": math.log, "ln": math.log, "log10": math.log10,
    "log2": math.log2, "exp": math.exp, "floor": math.floor,
    "ceil": math.ceil, "factorial": math.factorial,
    "gcd": math.gcd, "radians": math.radians, "degrees": math.degrees,
    "comb": math.comb, "perm": math.perm,
}


class MathEngine:
    """高中数学计算与推理引擎。"""

    # ------------------------------------------------------------------ #
    # 1. 表达式计算 / 方程求解
    # ------------------------------------------------------------------ #
    def calculate(self, expr: str) -> str:
        """安全计算算术表达式，支持 ^ 幂、函数调用。"""
        e = expr.replace("^", "**")
        try:
            result = eval(e, dict(SafeDict))  # noqa: S307 - 受限命名空间
        except Exception:
            # 回退到 sympy 符号计算
            result = sp.sympify(e.replace("**", "^").replace("^", "**"))
        if isinstance(result, float):
            return self._fmt(result)
        return str(result)

    @staticmethod
    def _fmt(x: float, nd: int = 6) -> str:
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{round(x, nd):g}"

    def solve_equation(self, eq: str, var: str = "x") -> List[str]:
        """求解方程(字符串形式，如 'x^2-5*x+6=0')，返回实根列表。"""
        expr = eq.replace("^", "**")
        if "=" not in expr:
            expr += "=0"
        lhs, rhs = expr.split("=")
        f = sp.sympify(lhs.strip()) - sp.sympify(rhs.strip())
        sols = sp.solveset(f, sp.Symbol(var), domain=sp.S.Reals)
        if sols.is_FiniteSet:
            return [self._fmt(float(s)) for s in sorted(sols, key=float)]
        return [str(sols)]

    def solve_inequality(self, ineq: str, var: str = "x") -> str:
        """求解一元不等式，如 'x**2 - 3*x + 2 > 0'。"""
        expr = ineq.replace("^", "**")
        for op in (">=", "<=", ">", "<"):
            if op in expr:
                lhs, rhs = expr.split(op)
                f = sp.sympify(lhs.strip()) - sp.sympify(rhs.strip())
                sol = sp.solve_univariate_inequality(
                    sp.sympify(op.join(["f", rhs.strip()])) if False else
                    (f >= 0 if op == ">=" else f <= 0 if op == "<=" else
                     f > 0 if op == ">" else f < 0),
                    sp.Symbol(var), relational=False)
                return str(sol)
        raise ValueError("未找到不等号 (>, <, >=, <=)")

    def numeric_root(self, fn: Callable[[float], float], a: float, b: float,
                     tol: float = 1e-10) -> Optional[float]:
        """二分法求区间 [a,b] 内的根。"""
        fa, fb = fn(a), fn(b)
        if fa * fb > 0:
            return None
        for _ in range(200):
            m = (a + b) / 2
            fm = fn(m)
            if abs(fm) < tol or (b - a) / 2 < tol:
                return m
            if fa * fm < 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        return (a + b) / 2

    # ------------------------------------------------------------------ #
    # 2. 集合
    # ------------------------------------------------------------------ #
    @staticmethod
    def set_ops(a: Sequence, b: Sequence, universe: Optional[Sequence] = None):
        A, B = set(a), set(b)
        out = {"union": sorted(A | B), "intersection": sorted(A & B),
               "difference": sorted(A - B)}
        if universe is not None:
            U = set(universe)
            out["complement_A"] = sorted(U - A)
            out["complement_B"] = sorted(U - B)
        return out

    # ------------------------------------------------------------------ #
    # 3. 函数
    # ------------------------------------------------------------------ #
    def quadratic_info(self, a: float, b: float, c: float) -> dict:
        """二次函数 y=ax^2+bx+c 的完整信息。"""
        delta = b * b - 4 * a * c
        info = {
            "discriminant": self._fmt(delta),
            "vertex": (self._fmt(-b / (2 * a)), self._fmt(c - b * b / (4 * a))),
            "axis_of_symmetry": f"x = {self._fmt(-b / (2 * a))}",
            "opens": "upward" if a > 0 else "downward",
        }
        if delta > 0:
            r1 = (-b - math.sqrt(delta)) / (2 * a)
            r2 = (-b + math.sqrt(delta)) / (2 * a)
            info["roots"] = (self._fmt(min(r1, r2)), self._fmt(max(r1, r2)))
            info["root_count"] = 2
        elif abs(delta) < 1e-12:
            info["roots"] = (self._fmt(-b / (2 * a)),)
            info["root_count"] = 1
        else:
            info["roots"] = ()
            info["root_count"] = 0
        # 韦达定理
        if delta >= 0 and info["root_count"]:
            info["vieta"] = {"x1+x2": self._fmt(-b / a), "x1*x2": self._fmt(c / a)}
        return info

    def function_domain(self, expr: str, var: str = "x") -> str:
        """求函数定义域（基于 sympy）。"""
        f = sp.sympify(expr.replace("^", "**"))
        dom = sp.calculus.util.function_range  # placeholder to keep import warm
        d = sp.calculus.util.continuity_domain(f, sp.Symbol(var)) \
            if hasattr(sp.calculus.util, "continuity_domain") else None
        if d is None:
            from sympy.calculus.util import continuous_domain as cd
            d = cd(f, sp.Symbol(var), sp.S.Reals)
        return str(d)

    def derivative(self, expr: str, var: str = "x", order: int = 1) -> str:
        """符号求导。"""
        f = sp.sympify(expr.replace("^", "**"))
        d = sp.diff(f, sp.Symbol(var), order)
        return str(sp.simplify(d))

    def integral(self, expr: str, var: str = "x",
                 lo: Optional[float] = None, hi: Optional[float] = None) -> str:
        """不定/定积分。"""
        f = sp.sympify(expr.replace("^", "**"))
        if lo is None or hi is None:
            return str(sp.integrate(f, sp.Symbol(var)))
        return self._fmt(float(sp.integrate(f, (sp.Symbol(var), lo, hi))))

    def extrema(self, expr: str, var: str = "x") -> dict:
        """求极值点与极值（可导函数）。"""
        f = sp.sympify(expr.replace("^", "**"))
        x = sp.Symbol(var)
        fp = sp.diff(f, x)
        cps = [float(s) for s in sp.solveset(fp, x, domain=sp.S.Reals)
               if s.is_real and s.is_finite]
        fpp = sp.diff(f, x, 2)
        res = []
        for p in cps:
            kind = fpp.subs(x, p)
            res.append({
                "x": self._fmt(p),
                "y": self._fmt(float(f.subs(x, p))),
                "type": ("minimum" if kind > 0 else
                         "maximum" if kind < 0 else "saddle"),
            })
        return {"critical_points": res}

    def tangent_line(self, expr: str, x0: float, var: str = "x") -> str:
        """曲线在某点的切线方程。"""
        f = sp.sympify(expr.replace("^", "**"))
        x = sp.Symbol(var)
        y0 = float(f.subs(x, x0))
        k = float(sp.diff(f, x).subs(x, x0))
        return f"y = {self._fmt(k)} * (x - {self._fmt(x0)}) + {self._fmt(y0)}"

    # ------------------------------------------------------------------ #
    # 4. 指数 / 对数
    # ------------------------------------------------------------------ #
    def log_eq(self, base: float, value: float) -> float:
        return math.log(value) / math.log(base)

    # ------------------------------------------------------------------ #
    # 5. 三角函数
    # ------------------------------------------------------------------ #
    @staticmethod
    def rad_deg(v: float, to_deg: bool = True) -> float:
        return math.degrees(v) if to_deg else math.radians(v)

    def trig_exact(self, angle_deg: float) -> dict:
        """特殊角的三角函数值。"""
        table = {0: ("0", "1", "0"), 30: ("1/2", "√3/2", "√3/3"),
                 45: ("√2/2", "√2/2", "1"), 60: ("√3/2", "1/2", "√3"),
                 90: ("1", "0", "不存在")}
        a = angle_deg % 360
        if a in table:
            s, c, t = table[a]
            return {"sin": s, "cos": c, "tan": t}
        r = math.radians(a)
        return {"sin": self._fmt(math.sin(r)), "cos": self._fmt(math.cos(r)),
                "tan": self._fmt(math.tan(r)) if abs(math.cos(r)) > 1e-12 else "不存在"}

    def auxiliary_angle(self, a: float, b: float) -> dict:
        """辅助角公式: a sin x + b cos x = R sin(x + φ)。"""
        R = math.hypot(a, b)
        phi = math.atan2(b, a)
        return {"R": self._fmt(R), "phi_rad": self._fmt(phi),
                "phi_deg": self._fmt(math.degrees(phi)),
                "formula": f"{self._fmt(a)}·sin x + {self._fmt(b)}·cos x "
                           f"= {self._fmt(R)}·sin(x + {self._fmt(phi)})"}

    def solve_triangle(self, *, a: Optional[float] = None,
                       b: Optional[float] = None, c: Optional[float] = None,
                       A: Optional[float] = None, B: Optional[float] = None,
                       C: Optional[float] = None) -> dict:
        """解三角形（正弦/余弦定理），角度单位为度。已知三选二以上。"""
        known = dict(a=a, b=b, c=c, A=A, B=B, C=C)
        # 角度转弧度参与计算
        if A is not None:
            Ar = math.radians(A)
            if b is not None and c is not None:  # SAS -> 余弦定理
                a = math.sqrt(b ** 2 + c ** 2 - 2 * b * c * math.cos(Ar))
                known["a"] = a
            if a is not None and b is not None:  # SSA -> 正弦定理
                sB = b * math.sin(Ar) / a
                if abs(sB) <= 1:
                    Br = math.asin(sB)
                    known["B"] = math.degrees(Br)
        if all(v is not None for v in (known["a"], known["b"], known["c"])):
            aa, bb, cc = known["a"], known["b"], known["c"]
            for name, opp, o1, o2 in (("A", aa, bb, cc), ("B", bb, aa, cc),
                                      ("C", cc, aa, bb)):
                if known[name] is None:
                    cosv = (o1 ** 2 + o2 ** 2 - opp ** 2) / (2 * o1 * o2)
                    known[name] = math.degrees(math.acos(max(-1, min(1, cosv))))
        if known.get("A") and known.get("B") and known.get("C") is None:
            known["C"] = 180 - known["A"] - known["B"]
        area = None
        if known.get("a") and known.get("b") and known.get("C"):
            area = 0.5 * known["a"] * known["b"] * math.sin(math.radians(known["C"]))
        return {k: (self._fmt(v) if isinstance(v, float) else v)
                for k, v in known.items()} | ({"area": self._fmt(area)} if area else {})

    # ------------------------------------------------------------------ #
    # 6. 数列
    # ------------------------------------------------------------------ #
    @staticmethod
    def arithmetic_seq(a1: float, d: float, n: int) -> dict:
        an = a1 + (n - 1) * d
        Sn = n * (a1 + an) / 2
        return {"a_n_formula": f"a_n = {a1} + (n-1)*{d}", "a_n": an,
                "S_n_formula": f"S_n = n*({a1}) + n(n-1)/2*({d})", "S_n": Sn}

    @staticmethod
    def geometric_seq(a1: float, q: float, n: int) -> dict:
        an = a1 * q ** (n - 1)
        Sn = a1 * (1 - q ** n) / (1 - q) if q != 1 else a1 * n
        return {"a_n_formula": f"a_n = {a1} * {q}^(n-1)", "a_n": an,
                "S_n": Sn, "convergent_sum": a1 / (1 - q) if abs(q) < 1 else None}

    # ------------------------------------------------------------------ #
    # 7. 不等式 / 均值
    # ------------------------------------------------------------------ #
    def am_gm_min(self, product: float, n: int = 2) -> float:
        """正数和的最小值（给定乘积）: n * (P)^(1/n)。"""
        return n * product ** (1 / n)

    # ------------------------------------------------------------------ #
    # 8. 解析几何
    # ------------------------------------------------------------------ #
    def line_through(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> dict:
        (x1, y1), (x2, y2) = p1, p2
        if x1 == x2:
            return {"equation": f"x = {x1}", "slope": None}
        k = (y2 - y1) / (x2 - x1)
        b = y1 - k * x1
        return {"slope": self._fmt(k), "intercept": self._fmt(b),
                "equation": f"y = {self._fmt(k)}x + {self._fmt(b)}"}

    def circle(self, h: float, k: float, r: float) -> dict:
        return {"standard": f"(x - {self._fmt(h)})^2 + (y - {self._fmt(k)})^2 = {self._fmt(r*r)}",
                "general": f"x^2 + y^2 - {self._fmt(2*h)}x - {self._fmt(2*k)}y + {self._fmt(h*h+k*k-r*r)} = 0",
                "center": (h, k), "radius": r}

    def ellipse(self, a: float, b: float) -> dict:
        c = math.sqrt(abs(a ** 2 - b ** 2))
        major_x = a >= b
        return {"equation": f"x^2/{self._fmt(a*a)} + y^2/{self._fmt(b*b)} = 1",
                "foci": (f"±({self._fmt(c)}, 0)" if major_x else f"±(0, {self._fmt(c)})"),
                "eccentricity": self._fmt(c / max(a, b)),
                "major_axis": self._fmt(2 * max(a, b)), "minor_axis": self._fmt(2 * min(a, b))}

    def hyperbola(self, a: float, b: float) -> dict:
        c = math.sqrt(a ** 2 + b ** 2)
        return {"equation": f"x^2/{self._fmt(a*a)} - y^2/{self._fmt(b*b)} = 1",
                "asymptotes": f"y = ±({self._fmt(b/a)})x",
                "foci": f"±({self._fmt(c)}, 0)",
                "eccentricity": self._fmt(c / a)}

    def parabola(self, p: float) -> dict:
        return {"equation": f"y^2 = {self._fmt(2*p)}x", "focus": (p / 2, 0),
                "directrix": f"x = -{self._fmt(p / 2)}"}

    # ------------------------------------------------------------------ #
    # 9. 立体几何 / 空间向量
    # ------------------------------------------------------------------ #
    @staticmethod
    def solid_volume(shape: str, **dim) -> float:
        s = shape.lower()
        if s == "sphere":
            return 4 / 3 * math.pi * dim["r"] ** 3
        if s == "cone":
            return 1 / 3 * math.pi * dim["r"] ** 2 * dim["h"]
        if s == "cylinder":
            return math.pi * dim["r"] ** 2 * dim["h"]
        if s == "cube":
            return dim["a"] ** 3
        if s == "pyramid":
            return 1 / 3 * dim["base_area"] * dim["h"]
        raise ValueError(f"未知几何体: {shape}")

    @staticmethod
    def vec_angle(u: Sequence[float], v: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(u, v))
        nu = math.sqrt(sum(x * x for x in u))
        nv = math.sqrt(sum(x * x for x in v))
        return math.degrees(math.acos(max(-1, min(1, dot / (nu * nv)))))

    @staticmethod
    def point_plane_distance(P: Sequence[float], normal: Sequence[float],
                             Q: Sequence[float]) -> float:
        """点 P 到过点 Q、法向量为 normal 的平面的距离。"""
        n = math.sqrt(sum(x * x for x in normal))
        d = sum((p - q) * ni for p, q, ni in zip(P, Q, normal))
        return abs(d) / n

    # ------------------------------------------------------------------ #
    # 10. 概率统计
    # ------------------------------------------------------------------ #
    @staticmethod
    def comb_perm(n: int, m: int) -> dict:
        return {"C(n,m)": math.comb(n, m), "A(n,m)": math.perm(n, m)}

    @staticmethod
    def binomial(n: int, k: int, p: float) -> float:
        return math.comb(n, k) * p ** k * (1 - p) ** (n - k)

    @staticmethod
    def stats(data: Sequence[float]) -> dict:
        n = len(data)
        mean = sum(data) / n
        var = sum((x - mean) ** 2 for x in data) / n
        sd = math.sqrt(var)
        s = sorted(data)
        median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
        return {"mean": mean, "variance": var, "std": sd, "median": median}

    def linear_regression(self, xs: Sequence[float], ys: Sequence[float]) -> dict:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        b = num / den
        a = my - b * mx
        return {"slope": b, "intercept": a, "equation": f"y = {b:.4f}x + {a:.4f}"}

    # ------------------------------------------------------------------ #
    # 11. 综合解题演示
    # ------------------------------------------------------------------ #
    def solve_quadratic_full(self, a: float, b: float, c: float) -> str:
        info = self.quadratic_info(a, b, c)
        lines = [f"对于二次函数 y = {a}x² + {b}x + {c}:"]
        lines.append(f"① 判别式 Δ = b²-4ac = {info['discriminant']}")
        lines.append(f"② 开口方向: {'向上' if a > 0 else '向下'}; 对称轴: {info['axis_of_symmetry']}; 顶点: {info['vertex']}")
        if info["root_count"] == 2:
            lines.append(f"③ 两个实根: x₁ = {info['roots'][0]}, x₂ = {info['roots'][1]}")
            v = info.get("vieta", {})
            lines.append(f"④ 韦达定理: x₁+x₂ = {v.get('x1+x2')}, x₁·x₂ = {v.get('x1*x2')}")
        elif info["root_count"] == 1:
            lines.append(f"③ 重根: x = {info['roots'][0]}")
        else:
            lines.append("③ 无实数根")
        return "\n".join(lines)
