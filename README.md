# 🐒 Coder_monkey_AI — 自研 AI 大模型（高三数学特化版）

`Coder_monkey_AI` 是一个具备 **高中三年级（高考级）数学能力** 的自研 AI 模型，
采用「意图路由 + 符号计算内核 + 公式知识库 + 多轮对话记忆」的四层架构。

## 架构

```
用户问题 ──► IntentRouter (正则意图识别)
                 │
                 ▼
           MathEngine (SymPy 符号推理 + 数值算法)
                 │
     ┌───────────┼──────────────┐
     ▼           ▼              ▼
KnowledgeBase  DialogMemory   解答输出
(公式检索)    (多轮记忆)
```

- `coder_monkey_ai/model.py` —— 主模型类 `CoderMonkeyAI`（ask/batch 接口）
- `coder_monkey_ai/math_engine.py` —— 数学推理内核 `MathEngine`
- `tests/test_coder_monkey_ai.py` —— 24 项单元 + 端到端评测（全部通过 ✅）
- `demo.py` —— 快速演示脚本

## 覆盖的高三数学能力

| 模块 | 能力 |
|------|------|
| 集合 | 并/交/补/差 |
| 函数 | 定义域、二次函数判别式/顶点/韦达定理、零点 |
| 方程/不等式 | 一元二次、无理方程(sympy solveset)、数值二分法、一元不等式解集 |
| 指对幂 | 指数对数运算、换底 |
| 三角 | 特殊角精确值、辅助角公式、正弦/余弦定理解三角形 |
| 数列 | 等差/等比通项与求和 |
| 导数 | 符号求导、极值、切线、定积分 |
| 解析几何 | 直线、圆、椭圆、双曲线、抛物线（焦点/离心率/渐近线） |
| 立体几何 | 球/锥/柱体积、空间向量夹角、点到平面距离 |
| 概率统计 | 排列组合、二项分布、均值方差中位数、线性回归 |

## 使用

```bash
pip install sympy
python demo.py          # 运行演示
python -m unittest tests.test_coder_monkey_ai -v   # 运行测试
```

```python
from coder_monkey_ai import CoderMonkeyAI

ai = CoderMonkeyAI()
print(ai.ask("分析二次函数 x^2 -5x +6 = 0"))
# 对于二次函数 y = 1.0x² + -5.0x + 6.0:
# ① 判别式 Δ = b²-4ac = 1
# ② 开口方向: 向上; 对称轴: x = 2.5; 顶点: ('2.5', '-0.25')
# ③ 两个实根: x₁ = 2, x₂ = 3
# ④ 韦达定理: x₁+x₂ = 5, x₁·x₂ = 6

print(ai.ask("求 x^3-3*x 的极值"))
print(ai.ask("椭圆 a=5 b=3 的焦点和离心率"))
print(ai.ask("帮助"))   # 查看全部题目格式
```

## 交互示例

```
Q: 解不等式 x^2-3*x+2 > 0
A: 不等式解集: Union(Interval.open(-oo, 1), Interval.open(2, oo))

Q: 求导 x^3+2*x
A: d/dx [x^3+2*x] = 3*x**2 + 2

Q: 等比数列 a1=1 q=2 n=10
A: 等比数列: a_n = 1.0 * 2.0^(n-1); a_n = 512.0; S_n = 1023.0

Q: 组合 C(10,3)
A: C(10,3) = 120, A(10,3) = 720
```
