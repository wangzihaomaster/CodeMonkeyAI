from coder_monkey_ai import CoderMonkeyAI

m = CoderMonkeyAI()
print(m.ask("你好"))
print("-" * 50)
qs = [
    "计算 2^10 + sqrt(144)",
    "分析二次函数 x^2 -5x +6 = 0",
    "解方程 x^2+2*x-7=0",
    "解不等式 x^2-3*x+2 > 0",
    "求导 x^3+2*x",
    "积分 sin(x)",
    "求 x^3-3*x 的极值",
    "x^2 在 x=1 处的切线",
    "sin30度",
    "等差数列 a1=2 d=3 n=10",
    "等比数列 a1=1 q=2 n=10",
    "椭圆 a=5 b=3 的焦点和离心率",
    "球体积 r=3",
    "组合 C(10,3)",
    "统计 1 2 3 4 5",
    "查询公式 韦达定理",
]
for q in qs:
    print(f"Q: {q}")
    print(f"A: {m.ask(q)}\n")
