#!/usr/bin/env python3
# ⚠️ AI-assisted; verify. / 生成AI使用・要検証
"""cuda_fused_solve — nsolve (方程式を解く除算 L_a⁺x) の 融合カーネル (Triton)。

  1 プログラム = 1 要素の 完全な solve が レジスタ内で 完結する:
    ① L_a の構築 (配線表 T から・積なしの 重み和)
    ② Ben-Israel 反復 X ← X(2I − L X) × K 回 (乗算のみ・判断/ピボット/除算なし)
    ③ y = X·x
    ④ 二層検算: 前向き残差 ‖L y − x‖ → 厳密解 / 正規方程式 ‖Lᵀ(Ly−x)‖ → 最小二乗(SING)
       / どちらも 不成立 → SING|INEXACT — 「解けたフリ」を カーネル内で 構造的に 禁止
    ⑤ 入力フラグの OR 伝播

  素朴実装は 反復ごとに カーネル起動+HBM 往復(K=25 → 50 回の bmm)。融合版は 1 起動・
  HBM は 入出力 1 往復。tl.dot は input_precision="ieee" (tf32 の 黙った精度落ちを 拒否)。

  意味論の 正: julia/NestedSeries.jl の nsolve_left (フラグ規約も 同じ)。
  検証: torch.linalg.pinv(float64) との 値照合 + 零因子バッテリでの フラグ照合。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import triton
import triton.language as tl
from cuda_total import Tot, GE, LE, SUNK, wiring_tensor
# 「一意の厳密解なし(最小二乗)」= 順序層の 語彙で SING_F = GE|LE|SUNK(境界なし+符号不明)。
# INEXACT_F は 順序層が 空けている bit3 への **合法な 相乗り**(検算層と 同じビット)。
# 下位3ビット = 順序層 / bit3 = 検算層 という この混載規約は total_core の docstring に 明記。
from total_core import SING_F, INEXACT_F


@triton.jit
def _solve_kernel(Tptr, av_ptr, af_ptr, xv_ptr, xf_ptr, yv_ptr, yf_ptr,
                  B, M: tl.constexpr, K: tl.constexpr,
                  TOL: tl.constexpr, SINGc: tl.constexpr, INEXc: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= B:
        return
    r = tl.arange(0, M)
    base = pid * M
    a = tl.load(av_ptr + base + r)
    x = tl.load(xv_ptr + base + r)
    fa = tl.load(af_ptr + base + r).to(tl.int32)
    fx = tl.load(xf_ptr + base + r).to(tl.int32)
    inflag = tl.max(fa | fx, 0)                          # 入力フラグの OR (要素単位)

    # ① L[k,j] = Σ_i T[k,i,j]·a_i — 配線の 重み和 (積の 融合なし)
    L = tl.zeros((M, M), dtype=tl.float32)
    for i in tl.static_range(0, M):
        Ti = tl.load(Tptr + r[:, None] * M * M + i * M + r[None, :])
        ai = tl.load(av_ptr + base + i)
        L += ai * Ti

    # ② Ben-Israel: X₀ = Lᵀ/(‖L‖₁‖L‖∞) → X(2I−LX) ×K (すべて レジスタ内)
    n1 = tl.max(tl.sum(tl.abs(L), 0), 0)
    ninf = tl.max(tl.sum(tl.abs(L), 1), 0)
    d = n1 * ninf
    X = tl.where(d > 0, tl.trans(L) / (d + 1e-38), tl.zeros((M, M), dtype=tl.float32))
    I2 = tl.where(r[:, None] == r[None, :], 2.0, 0.0)
    for _ in tl.static_range(0, K):
        LX = tl.dot(L, X, input_precision="ieee")
        X = tl.dot(X, I2 - LX, input_precision="ieee")

    # ③ y = X·x
    y = tl.sum(X * x[None, :], 1)

    # ④ 二層検算 (相対残差・fp32 の 正直な 閾値)
    Ly = tl.sum(L * y[None, :], 1)
    res = Ly - x
    r1 = tl.max(tl.abs(res), 0)
    r2 = tl.max(tl.abs(tl.sum(L * res[:, None], 0)), 0)   # Lᵀ·res
    sx = tl.max(tl.abs(x), 0) + 1e-30
    sL = tl.max(tl.abs(L)) + 1e-30
    exact = (r1 / sx) < TOL
    lsq = (r2 / (sL * sx)) < TOL
    f = tl.where(exact, 0, tl.where(lsq, SINGc, SINGc | INEXc)) | inflag

    tl.store(yv_ptr + base + r, y)
    tl.store(yf_ptr + base + r, tl.full((M,), 1, tl.int32) * f)


def fused_solve(T, a, x, K=25, tol=1e-3):
    """solve a·y = x (バッチ)。a, x: Tot か 生テンソル (..., M)。
       返り値 Tot: フラグ = 0(厳密解) / SING(最小二乗のみ) / SING|INEXACT(未収束) | 入力OR"""
    M = T.shape[0]
    at = a if isinstance(a, Tot) else Tot(torch.as_tensor(a, dtype=torch.float64))
    xt = x if isinstance(x, Tot) else Tot(torch.as_tensor(x, dtype=torch.float64))
    shp = at.val.shape
    av = at.val.reshape(-1, M).contiguous()
    xv = xt.val.reshape(-1, M).contiguous()
    af = at.flag.reshape(-1, M).contiguous()
    xf = xt.flag.reshape(-1, M).contiguous()
    B = av.shape[0]
    yv = torch.empty_like(av)
    yf = torch.empty((B, M), dtype=torch.uint8, device=av.device)
    _solve_kernel[(B,)](T.contiguous(), av, af, xv, xf, yv, yf,
                        B, M=M, K=K, TOL=tol, SINGc=int(SING_F), INEXc=int(INEXACT_F))
    return Tot(yv.reshape(shp), yf.reshape(shp))


def fused_solve_right(T, c, x, K=25, tol=1e-3):
    """solve y·c = x (右からの 割り算・バッチ)。非可換・非結合の 代数では 左右は 別物。
       右からの 掛け算 y ↦ y·c の 行列 R_c[k,i] = Σ_j T[k,i,j]·c_j は、配線表の i と j を
       入れ替えた 表 T'[k,i,j] = T[k,j,i] での「左からの 掛け算の 行列」そのもの
       ⟹ 同じ 融合カーネルに T' を 渡すだけ（共役の 恒等式に 頼らない — 任意の 代数で 成り立つ）。
       フラグの 意味は fused_solve と 同じ。"""
    return fused_solve(T.transpose(1, 2).contiguous(), c, x, K=K, tol=tol)


# ---------------------------------------------------------------- 微分できる solve（学習用）
def _mult_matrix(T, a, side):
    "左: L_a[k,j] = Σ_i T[k,i,j] a_i ／ 右: R_a[k,i] = Σ_j T[k,i,j] a_j（どちらも (…, M, M)）"
    return torch.einsum('kij,...i->...kj', T, a) if side == 'left' else torch.einsum('kij,...j->...ki', T, a)


def _two_layer_flags(L, y, x, tol):
    "カーネルの ④ 二層検算を torch で（precise 経路用・同じ 閾値・同じ 語彙）"
    res = (L @ y[..., None])[..., 0] - x
    r1 = res.abs().amax(-1) / (x.abs().amax(-1) + 1e-30)
    r2 = (L.transpose(-1, -2) @ res[..., None])[..., 0].abs().amax(-1) / ((L.abs().amax((-1, -2)) + 1e-30) * (x.abs().amax(-1) + 1e-30))
    f = torch.where(r1 < tol, 0, torch.where(r2 < tol, int(SING_F), int(SING_F) | int(INEXACT_F)))
    return f.to(torch.uint8)


class _SolveFn(torch.autograd.Function):
    """y = L(a)⁺ x の 自動微分。L(a) は a に 線形（配線の 重み和）。
       逆伝播は 擬似逆の 微分（Golub–Pereyra 1973）— 特異（零因子）でも 正しい:
         dL⁺ = −L⁺ dL L⁺ + L⁺L⁺ᵀ dLᵀ (I − L L⁺) + (I − L⁺L) dLᵀ L⁺ᵀ L⁺
       注意: 擬似逆は 階数が 変わる所で 不連続。零因子（SING）での a への 勾配は 階数を 保つ 方向の
       微分で、任意方向の 微分では ない — 旗 SING が その 状況を 知らせる。
       順伝播の 値: precise=False → 融合カーネル（fp32）／ True → float64 の pinv。
       旗は 値と 一緒に 返すが 微分しない（旗は 事実の 主張であって 連続量ではない）。"""
    @staticmethod
    def forward(ctx, a, x, T, side, precise, K, tol):
        T64 = T.double(); L = _mult_matrix(T64, a.double(), side)
        if precise:
            P = torch.linalg.pinv(L); y = (P @ x.double()[..., None])[..., 0]
            flag = _two_layer_flags(L, y, x.double(), tol)
            flag = flag[..., None].expand(y.shape).contiguous()
        else:
            out = (fused_solve if side == 'left' else fused_solve_right)(T, a.detach(), x.detach(), K=K, tol=tol)
            y, flag = out.val.double(), out.flag
            P = torch.linalg.pinv(L)                                      # 逆伝播用（値は カーネルの もの）
        y64 = (P @ x.double()[..., None])[..., 0]                         # 逆伝播は L⁺x の 微分（値の 精度と 独立に 一貫）
        ctx.save_for_backward(L, P, y64, x.double()); ctx.T, ctx.side, ctx.dtype = T64, side, a.dtype
        ctx.mark_non_differentiable(flag)
        return y.to(a.dtype), flag

    @staticmethod
    def backward(ctx, gy, gflag):
        L, P, y, x = ctx.saved_tensors; gy = gy.double(); M = L.shape[-1]
        I = torch.eye(M, dtype=L.dtype, device=L.device)
        col = lambda v: v[..., :, None]; row = lambda v: v[..., None, :]
        gx = (P.transpose(-1, -2) @ col(gy))[..., 0]                      # ∂/∂x = L⁺ᵀ gy
        # ∂/∂L ⟨gy, L⁺x⟩（Golub–Pereyra の 三項を 転置して 勾配に）:
        #   −gx yᵀ  +  (x − L y)(L⁺L⁺ᵀ gy)ᵀ  +  (L⁺ᵀ y)((I − L⁺L) gy)ᵀ
        res = x - (L @ col(y))[..., 0]                                    # 値域の 外の 残差（零因子のとき 非零）
        gL = -col(gx) @ row(y) \
             + col(res) @ row((P @ P.transpose(-1, -2) @ col(gy))[..., 0]) \
             + col((P.transpose(-1, -2) @ col(y))[..., 0]) @ row(((I - P @ L) @ col(gy))[..., 0])
        # a への 連鎖: L[k,j] = Σ_i T[k,i,j] a_i（左）／ L[k,i] = Σ_j T[k,i,j] a_j（右）
        ga = torch.einsum('kij,...kj->...i', ctx.T, gL) if ctx.side == 'left' else torch.einsum('kij,...ki->...j', ctx.T, gL)
        return ga.to(ctx.dtype), gx.to(ctx.dtype), None, None, None, None, None


def solve_diff(T, a, x, side='left', precise=False, K=25, tol=1e-3):
    """微分できる solve: side='left' は a·y = x、'right' は y·a = x。
       返り値 (y, flag): y は a と x へ 勾配が 流れる テンソル、flag は fused_solve と 同じ 語彙
       （0 = 厳密解 / SING = 最小二乗のみ / SING|INEXACT = 未収束）。
       precise=True で float64 の pinv（研究・検算用）、False で 融合カーネル（fp32・速い）。"""
    return _SolveFn.apply(a, x, T, side, precise, K, tol)


# ---------------------------------------------------------------- 参照実装(非融合・意味論の影)
def unfused_solve(T, av, K=25):
    "バッチ torch 実装 (毎反復 カーネル起動+HBM 往復) — ベンチの 比較対象・値の 二証人"
    M = T.shape[0]
    L = torch.einsum('kij,bi->bkj', T, av)
    n1 = L.abs().sum(1).amax(-1)
    ninf = L.abs().sum(2).amax(-1)
    d = (n1 * ninf).clamp(min=1e-38)
    X = L.transpose(1, 2) / d[:, None, None]
    I2 = 2 * torch.eye(M, device=av.device)
    for _ in range(K):
        X = torch.bmm(X, I2 - torch.bmm(L, X))
    return L, X


def self_test():
    dev = torch.device('cuda')
    torch.manual_seed(0)
    T = wiring_tensor('cd', 16, dev)
    print("cuda_fused_solve — 意味論の照合 (正: nsolve/pinv・フラグ: 二層検算)")

    B = 4096
    av = torch.randn(B, 16, device=dev, dtype=torch.float64)
    xv = torch.randn(B, 16, device=dev, dtype=torch.float64)
    # 零因子を 混ぜる: e3+e10 のスカラー倍 (rank 12/16)
    zi = torch.arange(0, B, 8)
    av[zi] = 0.0
    av[zi, 3] = 1.0; av[zi, 10] = 1.0
    y = fused_solve(T, av, xv)

    # ① 正則要素: 前向き残差ゼロ級・pinv(float64) と 一致・フラグ clean
    L64 = torch.einsum('kij,bi->bkj', T.double(), av)
    y_ref = torch.linalg.pinv(L64) @ xv[..., None]
    reg = torch.ones(B, dtype=torch.bool, device=dev); reg[zi] = False
    rel = (y.val.double()[reg] - y_ref[reg, :, 0]).abs().amax() / y_ref[reg].abs().amax()
    assert rel < 2e-3, f"正則の値照合 {rel}"
    assert int(y.flag[reg].amax()) == 0, "正則要素に 余計なフラグ"
    print(f"  ① 正則{int(reg.sum())}件: pinv(f64)と 相対 {rel:.1e} 一致・フラグ clean ✓")

    # ② 零因子 × 一般の x: 最小二乗 → SING (INEXACT なし)・pinv と 一致
    relz = (y.val.double()[zi] - y_ref[zi, :, 0]).abs().amax() / y_ref[zi].abs().amax()
    fz = y.flag[zi]
    assert relz < 2e-3, f"零因子の値照合 {relz}"
    assert bool(((fz & SING_F) == SING_F).all()) and int((fz & INEXACT_F).max()) == 0
    print(f"  ② 零因子{len(zi)}件: 最小二乗解が pinv と {relz:.1e} 一致・SING 正直 ✓")

    # ③ 零因子 × range 内の x: 厳密解 → フラグ clean
    y0 = torch.randn(len(zi), 16, device=dev, dtype=torch.float64)
    x_in = (L64[zi] @ y0[..., None])[..., 0]
    y_in = fused_solve(T, av[zi], x_in)
    assert int(y_in.flag.amax()) == 0
    print(f"  ③ 零因子×range内x: 厳密解・フラグ clean ✓")

    # ④ NaN 毒入力: 入口 Tot が 名指し → 出力へ OR 伝播・値は 有限
    bad = av[:4].clone(); bad[0, 0] = float('nan')
    yb = fused_solve(T, bad, xv[:4])
    assert torch.isfinite(yb.val).all() and int(yb.flag[0].min()) > 0
    print(f"  ④ NaN毒: 出力有限・フラグ伝播 ✓")
    print("★ 融合solve = nsolve の忠実な影 (値: pinv二証人・フラグ: 二層検算+入力OR)")


def self_test_right_and_grad():
    """右からの solve と 微分できる solve の 検算（2026-12 追加）。"""
    dev = torch.device('cuda')
    torch.manual_seed(0)
    T = wiring_tensor('cd', 16, dev)
    print("cuda_fused_solve — 右割り・微分 の 照合")
    B = 2048
    cv = torch.randn(B, 16, device=dev, dtype=torch.float64)
    xv = torch.randn(B, 16, device=dev, dtype=torch.float64)
    zi = torch.arange(0, B, 8); cv[zi] = 0.0; cv[zi, 3] = 1.0; cv[zi, 10] = 1.0   # 零因子を 混ぜる
    y = fused_solve_right(T, cv, xv)
    # ⑤ 右割り: pinv(R_c)(float64) と 一致・正則は clean・零因子は SING
    R64 = _mult_matrix(T.double(), cv, 'right')
    y_ref = (torch.linalg.pinv(R64) @ xv[..., None])[..., 0]
    reg = torch.ones(B, dtype=torch.bool, device=dev); reg[zi] = False
    rel = (y.val.double() - y_ref).abs().amax() / y_ref.abs().amax()
    assert rel < 2e-3 and int(y.flag[reg].amax()) == 0 and bool(((y.flag[zi] & SING_F) == SING_F).all())
    # 定義の 確認: 正則なら y·c = x（group_mul で 掛け戻す）
    from cuda_total import group_mul
    back = group_mul(T, Tot(y.val[reg]), Tot(cv[reg].float())).val.double()
    assert (back - xv[reg]).abs().amax() < 1e-3
    # 非結合の 代数で 左と 右は 別物（同じ c, x で 解が 違う）
    yl = fused_solve(T, cv[reg], xv[reg])
    assert (yl.val - y.val[reg]).abs().amax() > 1e-1
    print(f"  ⑤ 右割り {int(reg.sum())} 件: pinv(R_c) と 相対 {rel:.1e}・y·c = x・左割りとは 別の 解・零因子は SING ✓")
    # ⑥ 微分（precise=True, float64）: 有限差分と 照合
    #    正則: a と x の 両方。零因子: 擬似逆は 階数が 変わる所で 不連続なので、任意方向の 有限差分には
    #    意味が ない（a を 少し 動かすと 一般に 正則に 戻り 値が 跳ぶ）。Golub–Pereyra は 階数を 保つ 方向の
    #    微分 — 零因子では x 方向 と 零因子の 大きさ s（a = s·z, 階数 12 を 保つ）方向で 照合する。
    gc = lambda f, xs: torch.autograd.gradcheck(f, xs, eps=1e-6, atol=1e-5, rtol=1e-4)
    for side in ('left', 'right'):
        a = torch.randn(3, 16, device=dev, dtype=torch.float64, requires_grad=True)
        x = torch.randn(3, 16, device=dev, dtype=torch.float64, requires_grad=True)
        assert gc(lambda a_, x_: solve_diff(T, a_, x_, side=side, precise=True)[0], (a, x))
        z = cv[zi[:3]].clone(); sc = torch.rand(3, 1, device=dev, dtype=torch.float64).add(0.5).requires_grad_(True)
        assert gc(lambda s_, x_: solve_diff(T, s_ * z, x_, side=side, precise=True)[0], (sc, x))
    print("  ⑥ 微分（擬似逆の 微分, float64）: 正則は a・x、零因子は 階数を 保つ方向と x で 有限差分と 一致（左・右）✓")
    # ⑦ 融合カーネル経路: 値は fp32 で pinv と 一致・勾配は precise 経路と 同一（同じ 逆伝播）
    a = torch.randn(64, 16, device=dev, dtype=torch.float64, requires_grad=True); x = torch.randn(64, 16, device=dev, dtype=torch.float64)
    yk, fk = solve_diff(T, a, x, side='right'); (yk ** 2).sum().backward(); gk = a.grad.clone(); a.grad = None
    yp, fp = solve_diff(T, a, x, side='right', precise=True); (yp ** 2).sum().backward(); gp = a.grad.clone()
    assert (yk - yp).abs().amax() / yp.abs().amax() < 2e-3 and int(fk.max()) == 0 and int(fp.max()) == 0
    assert (gk - gp).abs().amax() / gp.abs().amax() < 2e-2
    print("  ⑦ 融合カーネル経路: 値は precise と fp32 精度で 一致・旗 clean・勾配も 一致 ✓")
    print("★ 右割り・微分できる solve: 意味論は nsolve と 同じ 二証人（pinv）で 裏づけ")


def benchmark():
    """厳密計測 (外部レビュー 2026-07-21 の 指摘を 実装):
       CUDA イベント計測・ウォームアップ 5 回・中央値 + [p10, p90]・同期は 計測区間の 外。
       計測対象は solve 本体のみ (入力生成・Tot 化・フラグ初期化は 区間外 — 併記)。
       環境: GPU 機種は 実行時に 印字・fp32 (tl.dot ieee)・K=25 固定。コンパイルは
       ウォームアップで 除外。"""
    import numpy as np
    dev = torch.device('cuda')
    torch.manual_seed(0)
    T = wiring_tensor('cd', 16, dev)
    print(f"\nGPU: {torch.cuda.get_device_name(0)} / fp32(ieee) / K=25 / 計測=solve本体のみ")

    def bench(fn, n_rep):
        for _ in range(5): fn()                            # ウォームアップ(コンパイル込み)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_rep):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))                 # ms
        a = np.array(ts)
        return np.median(a), np.quantile(a, 0.1), np.quantile(a, 0.9)

    hdr = f"{'B':>9} {'pinv(torch)':>16} {'非融合BI':>16} {'融合':>16} {'vs pinv':>8} {'vs 非融合':>9}"
    print(hdr)
    for B in (64, 1024, 16384, 262144, 1000000):
        av = torch.randn(B, 16, device=dev, dtype=torch.float64)
        xv = torch.randn(B, 16, device=dev, dtype=torch.float64)
        at, xt = Tot(av), Tot(xv)                          # 入口は 計測区間の 外
        a32 = av.float(); x32 = xv.float()
        L32 = torch.einsum('kij,bi->bkj', T, a32)
        n = 30 if B <= 16384 else 10
        p_m, p_l, p_h = bench(lambda: torch.bmm(torch.linalg.pinv(L32), x32[..., None]), n)
        u_m, u_l, u_h = bench(lambda: unfused_solve(T, a32), n)
        f_m, f_l, f_h = bench(lambda: fused_solve(T, at, xt), n)
        print(f"{B:>9,} {p_m:>8.2f}[{p_l:.2f},{p_h:.2f}] {u_m:>8.2f}[{u_l:.2f},{u_h:.2f}]"
              f" {f_m:>8.2f}[{f_l:.2f},{f_h:.2f}] {p_m/f_m:>7.1f}倍 {u_m/f_m:>8.1f}倍")
    print("(表示: 中央値[p10,p90] ms)")


def quality_report():
    """二層検算の 品質分布 (外部レビューの 指摘②): 相対残差
         r1 = ‖Ay−x‖/(‖x‖+ε)           … 前向き(厳密解の 主張)
         r2 = ‖Aᵀ(Ay−x)‖/(‖A‖‖Ay−x‖+ε) … 正規方程式(最小二乗の 主張)
       を フラグ階級別に 最大値・中央値・p99.9 で。フラグの 主張が 分布として 裏づくかの 検査。"""
    import numpy as np
    dev = torch.device('cuda')
    torch.manual_seed(1)
    T = wiring_tensor('cd', 16, dev)
    B = 200_000
    av = torch.randn(B, 16, device=dev, dtype=torch.float64)
    xv = torch.randn(B, 16, device=dev, dtype=torch.float64)
    zi = torch.arange(0, B, 4)                             # 25% を 零因子に
    av[zi] = 0.0; av[zi, 3] = 1.0; av[zi, 10] = 1.0
    y = fused_solve(T, av, xv)
    L = torch.einsum('kij,bi->bkj', T.double(), av)
    res = (L @ y.val.double()[..., None])[..., 0] - xv
    r1 = res.norm(dim=1) / (xv.norm(dim=1) + 1e-30)
    nr = (L.transpose(1, 2) @ res[..., None])[..., 0]
    r2 = nr.norm(dim=1) / (L.flatten(1).norm(dim=1) * res.norm(dim=1) + 1e-30)
    clean = (y.flag.amax(dim=1) == 0)
    sing = ~clean
    def stats(v):
        a = v.cpu().numpy()
        return f"max {a.max():.1e} / 中央値 {np.median(a):.1e} / p99.9 {np.quantile(a, 0.999):.1e}"
    print(f"\n品質分布 (B={B:,}, 零因子25%):")
    print(f"  clean({int(clean.sum()):,}件) の r1(前向き):   ", stats(r1[clean]))
    print(f"  SING ({int(sing.sum()):,}件) の r2(正規方程式): ", stats(r2[sing]))
    print(f"  SING の r1 (解なしの 正直な 大きさ):        ", stats(r1[sing]))
    assert float(r1[clean].max()) < 1e-3 and float(r2[sing].max()) < 1e-3
    print("  ★フラグの主張は 分布の 裾(p99.9・max)まで 裏づけられた")


if __name__ == "__main__":
    self_test()
    self_test_right_and_grad()
    benchmark()
    quality_report()
