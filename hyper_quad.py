#!/usr/bin/env python3
# ⚠️ AI-assisted; verify. / 生成AI使用・要検証（research ブランチ・未監査）
"""hyper_quad — 二次代数（Cayley–Dickson 系）の一変数関数を **スカラー関数 + 双線形** に還元する。

  x = a·e0 + v（v ⊥ e0）が 二次代数の元なら v² = −|v|²·e0 なので、実係数の解析関数 f について
      f(a + v) = Re f(a + i|v|) + (v/|v|) · Im f(a + i|v|)
  ── 行列関数 f(L_x)（hyper_transcend の経路）は 要らない。M×M の expm/logm/funm が
  スカラー関数 3〜4 本と (3M+2) 回の乗算に落ちる。行列経路は 二次代数でない配線
  （行列代数・巡回畳み込み・群環）のためだけに残す。

  経路:  split(x) → (a, v)
         n2 = |v|²                    双線形（v² = −n2·e0 は **検算する**、仮定しない）
         r  = rsqrt(n2)               (A) の rsqrt。n2 = 0 → r = 0（a/0 = 0 規約）
         u  = v·r,  s = n2·r          単位方向と |v|（n2 = 0 なら u = 0・s = 0 → 実数の場合が自動で出る）
         (Re, Im) = f_ℂ(a + i s)      複素スカラー関数を実関数 exp/expm1/log/sqrt/rsqrt/sin/cos (+atan2) で組む
         戻し:  Re·e0 + u·Im          虚部が u = 0 で落ちたのに Im ≠ 0（負の実数の log/sqrt）→ CPLX

  スカラー backend は 差し替え可能:
    np   : float64（numpy/math）。値だけ。検算層の旗は **事象**から: 飽和→OVER・虚部を落とした→CPLX・
           恒等式の残差→INEXACT（hyper_transcend と同じ語彙・同じ規律）。
    spec : (A) の f64 仕様 funcs_spec.Spec（../total-arith-hardware/remez）。値は 53 桁 dyadic、
           順序層の旗 (ge, le, sunk) が成分ごとに並走する（QHyper.oflag）。双線形は 有理数で厳密、
           仕様関数の入口で 53 桁に切り捨て（切り捨て = 大きさ ≤ 真 → ge を E1 則で合成）。
           **atan2 は (A) の 6 関数の外** → float64 で計算し 旗 11（界なし）で正直に示す（§ 未着手）。

  pow(x, p) は p ∈ ℝ のみ（exp(p·log x)）。代数値の指数 pow(x, y) は 非目標。
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
import numpy as np
from total_core import SING, CPLX, OVER, INEXACT, GE, LE, SUNK, cd_omega
from hyper_transcend import (Hyper, MAXF, e0, flags, _tot, _mul, _add,
                             hexp, hlog, hsqrt, hsin, hcos, hsinh, hcosh, hpow)

HERE = os.path.dirname(os.path.abspath(__file__))
REMEZ_DIR = os.path.normpath(os.path.join(HERE, "..", "total-arith-hardware", "remez"))


class QHyper(Hyper):
    """Hyper + 順序層の旗（成分ごと uint8: GE/LE/SUNK）。np backend では 全 0（何も主張しない）。"""
    __slots__ = ("oflag",)
    def __init__(self, c, flag=None, oflag=None):
        super().__init__(c, flag)
        self.oflag = np.zeros(len(self.c), dtype=np.uint8) if oflag is None else np.asarray(oflag, dtype=np.uint8)
    def __repr__(self):
        s = super().__repr__().replace("Hyper", "QHyper", 1)
        if self.oflag.any():
            s += "⟨" + ",".join("".join(t for b, t in ((GE, "≥"), (LE, "≤"), (SUNK, "?")) if f & b) or "=" for f in self.oflag) + "⟩"
        return s


# ================================================================ backend: np（float64）
class NpBackend:
    """スカラー = Python float。events に 検算層の事象（OVER/SING）を溜める。"""
    name = "np"
    def __init__(self): self.reset()
    def reset(self): self.events = 0; self.n_mul = self.n_add = 0; self.n_fn = {}
    def _sat(self, y):
        y = float(y)
        if math.isnan(y): self.events |= SING; return 0.0
        if abs(y) > MAXF: self.events |= OVER; return math.copysign(MAXF, y)
        return y
    def const(self, x): return float(x)
    def value(self, a): return float(a)
    def oflag(self, a): return 0
    def mul(self, a, b):
        self.n_mul += 1
        with np.errstate(over="ignore", invalid="ignore"): return self._sat(np.float64(a) * np.float64(b))
    def add(self, a, b):
        self.n_add += 1
        with np.errstate(over="ignore", invalid="ignore"): return self._sat(np.float64(a) + np.float64(b))
    def sub(self, a, b): return self.add(a, -b)
    def neg(self, a): return -a
    def half(self, a): return 0.5 * a                                   # 指数の減算（潰れ域以外は厳密）
    def twice(self, a): return self._sat(2.0 * a)
    def sum_sq(self, v):
        self.n_mul += len(v); self.n_add += max(0, len(v) - 1)
        with np.errstate(over="ignore", invalid="ignore"):
            return self._sat(sum(np.float64(t) * np.float64(t) for t in v)) if v else 0.0
    def _fn(self, name, f, a):
        self.n_fn[name] = self.n_fn.get(name, 0) + 1
        with np.errstate(all="ignore"): return self._sat(f(np.float64(a)))
    def exp(self, a):   return self._fn("exp", np.exp, a)
    def expm1(self, a): return self._fn("expm1", np.expm1, a)
    def log(self, a):   return self._fn("log", np.log, a)                # a > 0 でだけ呼ぶ（a = 0 → −MAX+OVER）
    def sqrt(self, a):  return self._fn("sqrt", np.sqrt, a)              # a ≥ 0 でだけ呼ぶ
    def rsqrt(self, a): return 0.0 if a == 0 else self._fn("rsqrt", lambda t: 1.0 / np.sqrt(t), a)   # a/0 = 0
    def sin(self, a):   return self._fn("sin", np.sin, a)
    def cos(self, a):   return self._fn("cos", np.cos, a)
    def atan2(self, y, x): return self._fn("atan2", lambda t: math.atan2(float(y), float(x)), 0.0)


# ================================================================ backend: spec（(A) の f64 仕様・順序旗つき）
def _e1(fa, fb):
    """積の旗合成（cuda_total._mul_flags と同じ E1 保守則）: ≥·≥=≥, ≤·≤=≤, =·x=x, ≥·≤=界なし。SUNK は伝播。"""
    ga, la, sa = fa; gb, lb, sb = fb
    ge = int((ga or gb) and not (la or lb)); le = int((la or lb) and not (ga or gb))
    nb = int((ga or gb) and (la or lb))
    return (ge or nb, le or nb, int(sa or sb))


class SpecBackend:
    """スカラー = (Fraction 値, (ge, le, sunk))。双線形は厳密、仕様関数は 53 桁入口で切り捨て。"""
    name = "spec"
    def __init__(self, cfg="f64"):
        sys.path.insert(0, REMEZ_DIR)
        from funcs_spec import Spec
        from tape_eval import round_spec, dy_from_fr, dy_to_fr
        self.spec = Spec(cfg); self._round = round_spec; self._from_fr = dy_from_fr; self._to_fr = dy_to_fr
        self.MAXV = dy_to_fr(self.spec.MAX); self.MINV = dy_to_fr(self.spec.MIN)
        self.reset()
    def reset(self): self.events = 0; self.n_mul = self.n_add = 0; self.n_fn = {}
    def const(self, x): return (Fr(float(x)), (0, 0, 0))
    def value(self, a):
        """厳密値 → float64。範囲外（双線形の厳密積は 2^±2148 まで育つ）は ±MAX に飽和し OVER 事象を記録。"""
        try:
            return float(a[0])
        except OverflowError:
            self.events |= OVER
            return MAXF if a[0] > 0 else -MAXF
    def oflag(self, a): g, l, s = a[1]; return (g * GE) | (l * LE) | (s * SUNK)
    @staticmethod
    def _true_zero(a): return a[0] == 0 and a[1][0] == 0          # 表示 0 かつ ge なし ⟹ 真も 0
    @staticmethod
    def _danger_zero(a): return a[0] == 0 and a[1][0] == 1        # 表示 0 + ge: 真値も符号も自由
    def mul(self, a, b):
        self.n_mul += 1
        if self._true_zero(a) or self._true_zero(b): return (Fr(0), (0, 0, 0))   # 真の 0 は 万物を吸収
        f = _e1(a[1], b[1])
        if self._danger_zero(a) or self._danger_zero(b): f = (f[0], f[1], 1)
        return (a[0] * b[0], f)
    def add(self, a, b):
        self.n_add += 1
        fin = tuple(int(p or q) for p, q in zip(a[1], b[1]))
        if fin == (0, 0, 0): return (a[0] + b[0], fin)
        if self._true_zero(a) and not self._danger_zero(b): return (b[0], b[1])   # 真の 0 は 加法単位元
        if self._true_zero(b) and not self._danger_zero(a): return (a[0], a[1])
        sign_known = fin[2] == 0
        same_sign = (a[0] > 0 and b[0] > 0) or (a[0] < 0 and b[0] < 0)
        if sign_known and same_sign: return (a[0] + b[0], fin)                  # |和| = |a| + |b| は単調
        return (a[0] + b[0], (1, 1, 1))                                         # 相殺しうる → 界なし + 符号不明
    def sub(self, a, b): return self.add(a, self.neg(b))
    def neg(self, a): return (-a[0], a[1])
    def half(self, a): return (a[0] / 2, a[1])
    def twice(self, a): return (a[0] * 2, a[1])
    def sum_sq(self, v):
        self.n_mul += len(v); self.n_add += max(0, len(v) - 1)
        f = (0, 0, 0)
        for t in v: f = tuple(int(p or q) for p, q in zip(f, _e1(t[1], t[1])))
        return (sum((t[0] * t[0] for t in v), Fr(0)), f)                       # 非負項の和: 旗は OR
    def _to_in(self, a):
        """Fraction → 仕様の入口（≤ 53 桁 dyadic）。切り捨て（|表示| ≤ |真| → ge）を E1 則で合成。"""
        sp = self.spec
        x, fr = self._round(self._from_fr(a[0]), "trunc", sp.Wout, sp.Emin, sp.Emax)
        if x[0] != 0 and abs(x[0]) == sp.MAX[0] and x[1] == sp.MAX[1] and fr == (1, 0, 0) and abs(a[0]) > self.MAXV:
            self.events |= OVER                                                  # 入口で溢れ
        return x, _e1(a[1], fr)
    def _fn(self, name, a):
        self.n_fn[name] = self.n_fn.get(name, 0) + 1
        x, fin = self._to_in(a)
        out, fo = self.spec.fn(name, x, flags=fin, mode="near")
        v = self._to_fr(out)
        if abs(v) == self.MAXV and fo == (1, 0, 0): self.events |= OVER          # 出口で溢れ（near の正常値は 11）
        if abs(v) == self.MINV and fo == (0, 1, 0): self.events |= OVER          # 潰れ（橋 to_verify と同じく OVER に倒す）
        return (v, fo)
    def exp(self, a):   return self._fn("exp", a)
    def expm1(self, a): return self._fn("expm1", a)
    def log(self, a):   return self._fn("log", a)
    def sqrt(self, a):  return self._fn("sqrt", a)
    def rsqrt(self, a): return self._fn("rsqrt", a)
    def sin(self, a):   return self._fn("sin", a)
    def cos(self, a):   return self._fn("cos", a)
    def atan2(self, y, x):
        """(A) の外。float64 の atan2 に 旗 11（界なし・符号は既知）。"""
        self.n_fn["atan2(np)"] = self.n_fn.get("atan2(np)", 0) + 1
        return (Fr(math.atan2(self.value(y), self.value(x))), (1, 1, 0))   # 範囲外は 飽和して渡す（角は 変わらない）


_BACKENDS = {}
def backend(name="np"):
    if name not in _BACKENDS:
        _BACKENDS[name] = NpBackend() if name == "np" else SpecBackend("f64")
    return _BACKENDS[name]


# ================================================================ 複素スカラー関数（backend 上で組む）
def _cosh_sinh(B, t):
    """cosh t = ½(e^t + e^-t)、sinh t = ½(expm1(t) − expm1(−t))（小さい t で相殺しない）。"""
    ep, en = B.exp(t), B.exp(B.neg(t))
    return B.half(B.add(ep, en)), B.half(B.sub(B.expm1(t), B.expm1(B.neg(t))))

def c_exp(B, a, s, n2):
    ea = B.exp(a); return B.mul(ea, B.cos(s)), B.mul(ea, B.sin(s))

def c_log(B, a, s, n2):
    q = B.add(B.mul(a, a), n2)                                   # |z|² = a² + |v|²（n2 を直接使う）
    return B.half(B.log(q)), B.atan2(s, a)                       # 主枝: Im ∈ [0, π]（s ≥ 0）

def c_sqrt(B, a, s, n2):
    """主平方根、相殺なし: |z| = sqrt(a² + n2)、
       a ≥ 0: Re = sqrt((|z| + a)/2), Im = s·rsqrt(2(|z| + a));  a < 0: Im = sqrt((|z| − a)/2), Re = s·rsqrt(2(|z| − a))。"""
    r = B.sqrt(B.add(B.mul(a, a), n2))
    if B.value(a) >= 0:
        t = B.add(r, a); return B.sqrt(B.half(t)), B.mul(s, B.rsqrt(B.twice(t)))
    t = B.sub(r, a); return B.mul(s, B.rsqrt(B.twice(t))), B.sqrt(B.half(t))

def c_sin(B, a, s, n2):
    ch, sh = _cosh_sinh(B, s); return B.mul(B.sin(a), ch), B.mul(B.cos(a), sh)
def c_cos(B, a, s, n2):
    ch, sh = _cosh_sinh(B, s); return B.mul(B.cos(a), ch), B.neg(B.mul(B.sin(a), sh))
def c_sinh(B, a, s, n2):
    ch, sh = _cosh_sinh(B, a); return B.mul(sh, B.cos(s)), B.mul(ch, B.sin(s))
def c_cosh(B, a, s, n2):
    ch, sh = _cosh_sinh(B, a); return B.mul(ch, B.cos(s)), B.mul(sh, B.sin(s))

def c_pow(p):
    def f(B, a, s, n2):
        lr, th = c_log(B, a, s, n2)                              # exp(p·log z)
        pc = B.const(p); m = B.exp(B.mul(pc, lr)); ang = B.mul(pc, th)
        return B.mul(m, B.cos(ang)), B.mul(m, B.sin(ang))
    return f


# ================================================================ 還元の本体
def is_quadratic(M):
    """Cayley–Dickson の配線（M = 2^k）は 二次代数。ここでは 次元だけで判定し、v² = −|v|² e0 は self_test で検算。"""
    return M >= 1 and (M & (M - 1)) == 0

def qreduce(fc, x, B=None):
    """f(a + v) = Re f(a + i|v|) + (v/|v|)·Im f(a + i|v|)。fc = 複素スカラー関数（上の c_*）。"""
    B = B or backend("np"); B.events = 0
    M = len(x); assert is_quadratic(M), f"M={M}: 二次代数でない配線には 行列経路を使う"
    a = B.const(x.c[0]); v = [B.const(t) for t in x.c[1:]]
    n2 = B.sum_sq(v)
    r = B.rsqrt(n2)                                              # n2 = 0 → 0
    s = B.mul(n2, r); u = [B.mul(t, r) for t in v]
    re, im = fc(B, a, s, n2)
    out = [re] + [B.mul(t, im) for t in u]
    vals = np.array([B.value(t) for t in out]); n2v, imv = B.value(n2), B.value(im)
    flag = int(x.flag) | B.events                                # 事象は 値の変換まで含めて集めてから確定
    if n2v == 0 and imv != 0: flag |= CPLX                       # u = 0 で 虚部を捨てた（負の実数の log/sqrt など）
    y = _tot(Hyper(vals, flag))
    return QHyper(y.c, int(y.flag), [B.oflag(t) for t in out])

def _resid_check(y, resid, tol=1e-6):
    """候補群: 定義恒等式の残差を検算、失敗なら INEXACT（hyper_transcend._candidate と同じ規律）。"""
    if y.flag & (SING | CPLX): return y
    with np.errstate(all="ignore"):                              # ±MAX 同士の差は inf になりうる（→ 残差大 → INEXACT）
        ok = resid(y) < tol * max(1.0, float(np.max(np.abs(y.c))))
    if ok: return y
    return QHyper(y.c, int(y.flag | INEXACT), y.oflag)

# ---- SAFE 群（全入力で全域）
def qexp(x, B=None):  return qreduce(c_exp, x, B)
def qsin(x, B=None):  return qreduce(c_sin, x, B)
def qcos(x, B=None):  return qreduce(c_cos, x, B)
def qsinh(x, B=None): return qreduce(c_sinh, x, B)
def qcosh(x, B=None): return qreduce(c_cosh, x, B)

# ---- CANDIDATE 群（主枝を計算 → 恒等式で検算）
def qlog(x, B=None):
    if not np.any(x.c): return QHyper(np.where(np.arange(len(x)) == 0, -MAXF, 0.0), int(x.flag | OVER))   # log 0 = −∞ → −MAX
    y = qreduce(c_log, x, B)
    return _resid_check(y, lambda w: float(np.max(np.abs(qexp(w, B).c - x.c))))
def qsqrt(x, B=None):
    y = qreduce(c_sqrt, x, B)
    return _resid_check(y, lambda w: float(np.max(np.abs(_mul(w, w).c - x.c))))
def qpow(x, p, B=None):
    """x^p（p ∈ ℝ）= exp(p·log x)。p ∈ ℤ⁺ でも同じ経路（左冪との一致は self_test で検算）。x = 0: 0^p = 0 (p>0)。
       検算: p = m/n（n ≤ 8, |m| ≤ 64 で float が厳密に表せる）なら (x^p)^n = x^m（m<0: (x^p)^n · x^{−m} = e0）。
       y = x^p ∈ ℝ[x] ≅ ℂ（可換・結合的）なので 左冪で十分。それ以外の p は 検算不能 → INEXACT（行列経路と同じ規律）。"""
    p = float(p)
    if not np.any(x.c):
        return QHyper(e0(len(x)) if p == 0 else np.zeros(len(x)), int(x.flag | (0 if p >= 0 else SING)))
    y = qreduce(c_pow(p), x, B)
    from hyper_transcend import left_power
    fp = Fr(p).limit_denominator(8)
    if float(fp) == p and abs(fp.numerator) <= 64:
        m, n = fp.numerator, fp.denominator
        if m >= 0:
            return _resid_check(y, lambda w: float(np.max(np.abs(left_power(w, n).c - left_power(x, m).c))))
        return _resid_check(y, lambda w: float(np.max(np.abs(_mul(left_power(w, n), left_power(x, -m)).c - e0(len(x))))))
    return QHyper(y.c, int(y.flag | INEXACT), y.oflag)


# ================================================================ self-test: 行列経路との一致・恒等式・連続性・零因子・コスト
def _rel(a, b):
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b)))); m = float(max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-300))
    return d / m

def _rand_x(rng, M, a=None, scale=0.5):
    c = np.concatenate([[rng.uniform(-1.5, 1.5) if a is None else a], scale * rng.standard_normal(M - 1)])
    return Hyper(c)

def check_quadratic_identity(Ms=(1, 2, 4, 8, 16, 32), n=20, seed=0):
    """v² = −|v|²·e0 を _mul（cd_omega の構造テンソル）で検算する。"""
    rng = np.random.default_rng(seed); worst = 0.0
    for M in Ms:
        for _ in range(n):
            v = np.concatenate([[0.0], rng.standard_normal(M - 1)]); n2 = float(np.dot(v, v))
            r = _mul(Hyper(v), Hyper(v)).c
            worst = max(worst, _rel(r, -n2 * e0(M)))
    return worst

def compare_matrix_path(Ms=(1, 2, 4, 8, 16), n=12, seed=1, B=None):
    """還元経路 vs 行列経路（同じ主枝）。戻り {名前: 最悪相対差}。"""
    rng = np.random.default_rng(seed); B = B or backend("np")
    pairs = [("exp", qexp, hexp), ("sin", qsin, hsin), ("cos", qcos, hcos), ("sinh", qsinh, hsinh), ("cosh", qcosh, hcosh),
             ("log", qlog, hlog), ("sqrt", qsqrt, hsqrt),
             ("pow0.5", lambda z, B=None: qpow(z, 0.5, B), lambda z: hpow(z, 0.5)),
             ("pow2.5", lambda z, B=None: qpow(z, 2.5, B), lambda z: hpow(z, 2.5))]
    worst = {name: 0.0 for name, _, _ in pairs}; flagdiff = {name: 0 for name, _, _ in pairs}
    inexact = {name: [0, 0] for name, _, _ in pairs}          # [還元, 行列] の INEXACT 回数（能力差: 検算できたか）
    for M in Ms:
        for _ in range(n):
            x = _rand_x(rng, M, a=rng.uniform(0.3, 1.8))      # 主枝が一致する領域: Re > 0・|v| < π
            for name, qf, hf in pairs:
                yq, yh = qf(x, B), hf(x)
                worst[name] = max(worst[name], _rel(yq.c, yh.c))
                flagdiff[name] += int((yq.flag & (SING | CPLX)) != (yh.flag & (SING | CPLX)))
                inexact[name][0] += int(bool(yq.flag & INEXACT)); inexact[name][1] += int(bool(yh.flag & INEXACT))
    return worst, flagdiff, inexact

def check_identities(Ms=(1, 2, 4, 8, 16), n=12, seed=2, B=None):
    rng = np.random.default_rng(seed); B = B or backend("np")
    ids = {"exp(log x)=x": 0.0, "log(exp x)=x (|v|<π)": 0.0, "sqrt(x)²=x": 0.0, "sin²+cos²=1": 0.0, "cosh²−sinh²=1": 0.0,
           "x^2=x·x": 0.0, "(x^½)²=x": 0.0}
    cplx = {k: 0 for k in ids}; cplx_wrong = 0                # CPLX（虚部を落とした）は 恒等式を免除するが、M=1 ∧ a<0 のときだけ許す
    one = lambda M: Hyper(e0(M))
    def upd(key, y, target):
        if y.flag & CPLX:
            cplx[key] += 1
            return
        ids[key] = max(ids[key], _rel(y.c, target))
    for M in Ms:
        for _ in range(n):
            x = _rand_x(rng, M, scale=0.6)
            lg = qlog(x, B); sq = qsqrt(x, B); h = qpow(x, 0.5, B)
            cplx_wrong += sum(int(bool(y.flag & CPLX)) for y in (lg, sq, h)) if not (M == 1 and x.c[0] < 0) else 0
            upd("exp(log x)=x", QHyper(qexp(lg, B).c, int(lg.flag)), x.c)
            upd("log(exp x)=x (|v|<π)", qlog(qexp(x, B), B), x.c)
            upd("sqrt(x)²=x", QHyper(_mul(sq, sq).c, int(sq.flag)), x.c)
            s, c = qsin(x, B), qcos(x, B)
            upd("sin²+cos²=1", _add(_mul(s, s), _mul(c, c)), one(M).c)
            sh, ch = qsinh(x, B), qcosh(x, B)
            upd("cosh²−sinh²=1", _add(_mul(ch, ch), Hyper(-_mul(sh, sh).c)), one(M).c)
            upd("x^2=x·x", qpow(x, 2, B), _mul(x, x).c)
            upd("(x^½)²=x", QHyper(_mul(h, h).c, int(h.flag)), x.c)
    return ids, cplx, cplx_wrong

def check_continuity(M=16, ks=range(0, 21), seed=3, B=None):
    """|v| → 0: f(a + v·10^-k) → f(a)·e0。距離の単調減少と 旗の不変（CPLX/SING が飛ばない）。"""
    rng = np.random.default_rng(seed); B = B or backend("np")
    a = 0.7; v = rng.standard_normal(M - 1)
    rows = {}
    for name, qf, sf in [("exp", qexp, math.exp), ("log", qlog, math.log), ("sqrt", qsqrt, math.sqrt),
                         ("sin", qsin, math.sin), ("cosh", qcosh, math.cosh)]:
        dist = []; fl = set()
        for k in ks:
            x = Hyper(np.concatenate([[a], v * 10.0 ** (-k)]))
            y = qf(x, B); dist.append(float(np.max(np.abs(y.c - sf(a) * e0(M))))); fl.add(int(y.flag))
        y0 = qf(Hyper(a * e0(M)), B)
        exact0 = float(np.max(np.abs(y0.c - sf(a) * e0(M))))
        mono = all(d2 <= d1 * 1.001 + 1e-15 for d1, d2 in zip(dist, dist[1:]))
        rows[name] = dict(first=dist[0], last=dist[-1], at0=exact0, mono=mono, flags=sorted(fl))
    return rows

def zero_divisor_log(B=None):
    """z = e3 + e10（セデニオンの零因子）: 行列経路 hlog → SING、還元経路 qlog → ℝ[z] ≅ ℂ の中の log。exp(log z) = z を検算。"""
    B = B or backend("np")
    z = Hyper([1.0 if i in (3, 10) else 0.0 for i in range(16)])
    w = qlog(z, B); back_q = qexp(w, B); back_h = hexp(Hyper(w.c))
    return dict(hlog_flag=flags(hlog(z)), qlog_flag=flags(w), w=w, resid_q=_rel(back_q.c, z.c), resid_h=_rel(back_h.c, z.c))

def cost_table(Ms=(1, 2, 4, 8, 16, 32)):
    """還元経路の演算数（backend の計数・実測）と 行列経路の積和数（解析: expm Padé13 = 6 matmul + s 二乗 + 1 solve ≈ (6+s+⅓)·M³）。"""
    B = NpBackend(); rows = []
    for M in Ms:
        x = Hyper(np.concatenate([[0.4], 0.3 * np.ones(M - 1)]))
        r = {}
        for name, qf in [("exp", qexp), ("log", qlog), ("sqrt", qsqrt), ("sin", qsin)]:
            B.reset(); qf(x, B) if name not in ("log", "sqrt") else qreduce({"log": c_log, "sqrt": c_sqrt}[name], x, B)
            r[name] = (B.n_mul, B.n_add, dict(B.n_fn))
        rows.append((M, r, round((6 + 0 + 1 / 3) * M ** 3)))
    return rows

def self_test(backend_name="np", verbose=True):
    B = backend(backend_name)
    print(f"hyper_quad self-test [backend={B.name}] — 恒等式は 検算する、仮定しない")
    w = check_quadratic_identity()
    print(f"  二次性 v² = −|v|²·e0 (M=1..32, _mul で検算): 最悪相対差 {w:.2e}"); assert w < 1e-12
    worst, fd, inx = compare_matrix_path(B=B)
    print("  行列経路との一致（M=1,2,4,8,16 × 12 点 = 60・主枝 Re>0）:")
    for k, v in worst.items():
        print(f"    {k:8s} 最悪相対差 {v:.2e}  SING/CPLX 不一致 {fd[k]}  INEXACT 還元 {inx[k][0]} / 行列 {inx[k][1]}")
    assert max(worst.values()) < 1e-9 and sum(fd.values()) == 0 and sum(v[0] for v in inx.values()) == 0
    ids, cplx, cplx_wrong = check_identities(B=B)
    print("  恒等式（M=1,2,4,8,16 × 12 点・a ∈ (−1.5,1.5)）: CPLX（M=1 ∧ a<0 の log/sqrt = 虚部を捨てた）は免除")
    for k, v in ids.items(): print(f"    {k:22s} 最悪相対差 {v:.2e}  CPLX 免除 {cplx[k]}")
    assert max(ids.values()) < 1e-9 and cplx_wrong == 0, f"CPLX が M=1∧a<0 以外で {cplx_wrong} 件"
    rows = check_continuity(B=B)
    print("  連続性 |v|→0 (M=16, v·10^-k, k=0..20):")
    for k, r in rows.items():
        print(f"    {k:5s} 距離 {r['first']:.2e} → {r['last']:.2e}  v=0 で {r['at0']:.1e}  単調 {'✓' if r['mono'] else '✗'}  旗 {r['flags']}")
        assert r["mono"] and r["at0"] < 1e-15 and r["flags"] == [0]
    zd = zero_divisor_log(B)
    print(f"  零因子 z=e3+e10 の log: 行列経路 flag={zd['hlog_flag']}(SING={bool(zd['hlog_flag'] & SING)})"
          f"  還元経路 flag={zd['qlog_flag']}  exp(log z)=z 残差: 還元 {zd['resid_q']:.1e} / 行列 exp {zd['resid_h']:.1e}")
    print(f"    w = {zd['w']}")
    assert (zd["hlog_flag"] & SING) and zd["qlog_flag"] == 0 and zd["resid_q"] < 1e-12 and zd["resid_h"] < 1e-12
    # 負の実数: log/sqrt は 虚部を捨てる → CPLX（行列経路と同じ）
    neg = Hyper([-1.0] + [0.0] * 15)
    assert (flags(qlog(neg, B)) & CPLX) and (flags(qsqrt(neg, B)) & CPLX) and (flags(hlog(neg)) & CPLX)
    # 全域: NaN/Inf/巨大/微小 で 例外なし・NaN なし
    rng = np.random.default_rng(5); bad = 0
    for c in [np.concatenate([[np.nan], np.zeros(15)]), np.concatenate([[np.inf], np.zeros(15)]),
              1e200 * rng.standard_normal(16), 1e-200 * rng.standard_normal(16), np.zeros(16), np.full(16, MAXF)]:
        for qf in (qexp, qlog, qsqrt, qsin, qcos, qsinh, qcosh, lambda z, B: qpow(z, 2.5, B), lambda z, B: qpow(z, -1.0, B)):
            y = qf(Hyper(c), B)
            if not np.isfinite(y.c).all(): bad += 1
    print(f"  全域性（NaN/Inf/1e±200/0/MAX × 9 関数 = 54）: NaN·Inf {bad}"); assert bad == 0
    print("  負の実数の log/sqrt → CPLX ✓")
    print("PASS")

def print_cost():
    print("コスト（乗算, 加算, スカラー関数呼び出し）— 還元経路は実測・行列経路は解析 (6+s+⅓)·M³ 積和 (expm, s=0)")
    for M, r, mat in cost_table():
        s = "  ".join(f"{k}: {v[0]}mul {v[1]}add {sum(v[2].values())}fn" for k, v in r.items())
        print(f"  M={M:>2}: {s}  | expm ≈ {mat} 積和")


if __name__ == "__main__":
    if "--cost" in sys.argv: print_cost()
    elif "--spec" in sys.argv: self_test("spec")
    else: self_test("np")
