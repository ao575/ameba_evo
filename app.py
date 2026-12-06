"""v5 走化性とムラのモデルを Streamlit で遊ぶアプリ

起動: このフォルダで  streamlit run app.py
"""
from __future__ import annotations

import colorsys
import io
import json
import math
import secrets
import time
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))  # 公開サーバーは UTC なので日本時間に固定
from collections import Counter
from dataclasses import asdict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from export import Recorder, build_zip
from foraging_model import BIT_NAMES, DIRS8, N_BITS, Params, World

st.set_page_config(page_title="アメーバの進化と繁殖", page_icon="🦠", layout="wide")
MAX_FRAMES = 300

# ====================================================================== プリセット
BASE = dict(size=80, steps=400, n0=100, donate=3, mature_size=12, max_size=100, p_dev=0.3, p_move=0.5,
            p_mate=0.3, lifespan=150, accident=0.005, mutation=0.01,
            food=1.0, maint=0.5, grow_cost=3.0, e_cap=5.0, e_init=10.0, e_child=5.0,
            f_max=5.0, regen=0.4, evolve_motility=True, motility_sd=0.05, move_cost=0.05,
            chemotaxis=0.0, evolve_chemotaxis=True, chemo_sd=0.05, sense_cost=0.0,
            patchiness=1.0, patch_scale=12.0, drift_every=0, seed=0)
PRESETS = {
    "場所によって栄養にムラがある": dict(),
    "栄養ムラが移動する": dict(drift_every=5),
    "栄養ムラなし": dict(patchiness=0.0),
}
NOTES = {
    "場所によって栄養にムラがある": "栄養がよく回復する場所と、ほとんど回復しない場所がある世界。走化性（栄養の方へ動く性質）が進化する？",
    "栄養ムラが移動する": "豊かな場所が5世代ごとに1マス右へずれていく。追いかけられる個体が有利？",
    "栄養ムラなし": "どこでも同じ速さで栄養が回復する。「場所によって栄養にムラがある」と、走化性の進化をくらべてみてください。",
}


def apply_preset():
    for k, v in {**BASE, **PRESETS[st.session_state.preset]}.items():
        st.session_state[f"p_{k}"] = v


if "preset" not in st.session_state:
    st.session_state.preset = next(iter(PRESETS))
    apply_preset()
for _k in ("res", "gifs", "elapsed", "zip"):
    st.session_state.setdefault(_k, None)


# ====================================================================== 遺伝子の多様性
GENE_MASK = ((1 << N_BITS) - 1) & ~1  # B0 は使われない遺伝子なので区別しない
EFF_BITS = np.arange(1, N_BITS)
N_TOP, IDX_GENO = 12, 210  # GIF・グラフで色分けする遺伝子型の数／パレット番号
GENO_COLORS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
               "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff"]
OTHER_COLOR = "#6e6e78"


class GenoTracker:
    """毎世代の遺伝子型の集計。全期間の合計と、グラフ用に間引いた各世代の内訳を持つ。"""

    def __init__(self, keep_every: int):
        self.total = Counter()
        self.samples = []  # (世代, {遺伝子型: 個体数})
        self.keep_every = keep_every

    def row(self, w, groups) -> dict:
        ids = np.fromiter(groups.keys(), dtype=np.int64, count=len(groups))
        if len(ids) == 0:
            self.samples.append((w.t, {}))
            return dict(genotypes=0, eff_genotypes=0.0, top_share=np.nan, hetero=np.nan)
        codes = w.code[ids] & GENE_MASK
        u, c = np.unique(codes, return_counts=True)
        d = dict(zip(u.tolist(), c.tolist()))
        self.total.update(d)
        if w.t % self.keep_every == 0:
            self.samples.append((w.t, d))
        pr = c / c.sum()
        f = ((codes[:, None] >> EFF_BITS[None, :]) & 1).mean(axis=0)
        return dict(genotypes=int(len(u)), eff_genotypes=float(np.exp(-(pr * np.log(pr)).sum())),
                    top_share=float(pr.max()), hetero=float(np.mean(2 * f * (1 - f))))


def _hex2rgb(h):
    return tuple(int(h[i: i + 2], 16) for i in (1, 3, 5))


def geno_color(code, top):
    return GENO_COLORS[top.index(code)] if code in top else OTHER_COLOR


def genotype_legend(res):
    top = res["top_codes"]
    chips = [f"<span style='display:inline-flex;align-items:center;margin:2px 10px 2px 0;white-space:nowrap'>"
             f"<span style='width:13px;height:13px;border-radius:3px;background:{geno_color(c, top)};margin-right:4px'></span>"
             f"<code>{rule_name(c)}</code></span>" for c in top]
    chips.append(f"<span style='color:{OTHER_COLOR}'>■</span> その他")
    return "".join(chips)


def diversity_tab(res, df):
    top = res["top_codes"]
    alive = df[df["pop"] > 0]
    if alive.empty:
        st.info("個体がいないので測れません。")
        return
    last = alive.iloc[-1]
    m = st.columns(5)
    m[0].metric("遺伝子型の数", int(last["genotypes"]), help="ちがうルールを持つ個体が何通りいるか")
    m[1].metric("実質的な遺伝子型の数", f"{last['eff_genotypes']:.1f}",
                help="個体数の偏りを考えた「実質的に何種類か」（シャノン多様度の指数）。1種類が独占すると1に近づく")
    m[2].metric("最多の遺伝子型の割合", f"{last['top_share']:.0%}")
    m[3].metric("遺伝的多様性", f"{last['hetero']:.2f}",
                help="ランダムに選んだ2個体で、ある遺伝子がちがう確率の平均。0＝全員同じ、0.5＝最大")
    m[4].metric("残っている系統", int(last.get("roots", 0)), help="最初の個体のうち、子孫が残っている数")
    st.caption("B0 は使われない遺伝子なので、B0 だけがちがうルールは同じ遺伝子型として数えています。")

    step = max(1, len(alive) // 400)
    g = alive.iloc[::step]
    a, b = st.columns(2)
    with a:
        st.markdown("**遺伝子型の数**")
        long = g.melt("step", ["genotypes", "eff_genotypes"], var_name="k", value_name="v")
        long["k"] = long["k"].map({"genotypes": "遺伝子型の数", "eff_genotypes": "実質的な数"})
        st.altair_chart(alt.Chart(long).mark_line().encode(
            x=alt.X("step:Q", title="世代"), y=alt.Y("v:Q", title="種類", scale=alt.Scale(type="log")),
            color=alt.Color("k:N", title=None)), width="stretch")
    with b:
        st.markdown("**遺伝的多様性と残っている系統の数**")
        st.altair_chart(alt.Chart(g).mark_line(color="#b279a2").encode(
            x=alt.X("step:Q", title="世代"), y=alt.Y("hetero:Q", title="遺伝的多様性", scale=alt.Scale(domain=[0, 0.5]))),
            width="stretch")
        st.altair_chart(alt.Chart(g).mark_line(color="#4c78a8").encode(
            x=alt.X("step:Q", title="世代"), y=alt.Y("roots:Q", title="系統の数")), width="stretch")

    st.markdown("**遺伝子型の移り変わり**（全期間で多かった12種。灰色＝それ以外）")
    names = [rule_name(c) for c in top]
    rows = []
    for t, d in res["geno_samples"]:
        n = sum(d.values())
        if n == 0:
            continue
        used = 0
        for c, nm in zip(top, names):
            v = d.get(c, 0)
            used += v
            rows.append((t, nm, v / n))
        rows.append((t, "その他", (n - used) / n))
    if rows:
        area = pd.DataFrame(rows, columns=["step", "遺伝子型", "割合"])
        order = names + ["その他"]
        area["o"] = area["遺伝子型"].map({nm: i for i, nm in enumerate(order)})
        st.altair_chart(alt.Chart(area).mark_area().encode(
            x=alt.X("step:Q", title="世代"),
            y=alt.Y("割合:Q", stack="normalize", title="割合", axis=alt.Axis(format="%")),
            color=alt.Color("遺伝子型:N", sort=order, scale=alt.Scale(domain=order, range=GENO_COLORS[: len(top)] + [OTHER_COLOR])),
            order=alt.Order("o:Q"),
            tooltip=["step", "遺伝子型", alt.Tooltip("割合:Q", format=".1%")]).properties(height=320), width="stretch")
        st.caption("GIF の色分け「遺伝子型」と同じ色です。")

    st.markdown("**最後の世代に多かった遺伝子型 TOP10**")
    fin = Counter(int(c) & GENE_MASK for c in res["final_codes"])
    tot = sum(fin.values())
    if tot:
        lines = ["| 色 | 遺伝子型（ルール） | 個体数 | 割合 |", "|---|---|---|---|"]
        for c, n in fin.most_common(10):
            lines.append(f"| <span style='color:{geno_color(c, top)}'>■</span> | `{rule_name(c)}` | {n} | {n / tot:.1%} |")
        st.markdown("\n".join(lines), unsafe_allow_html=True)


# ====================================================================== 計算
def run_world(p: Params, progress) -> dict:
    w = World(p)
    groups = w.tidy()
    every = max(1, math.ceil(p.steps / MAX_FRAMES))
    gt = GenoTracker(every)
    frames, stats = [], [{**w.stats(groups), **gt.row(w, groups)}]
    rec = Recorder(w, groups)

    def snap():
        own = w.owner.astype(np.int32)
        m = own >= 0
        safe = np.maximum(own, 0)
        size = np.bincount(own[m], minlength=w.n)
        cap = np.maximum(p.e_cap * size, 1e-9)
        efrac = np.clip(w.energy[: w.n] / cap, 0, 1) if w.n else np.zeros(0)
        return dict(
            t=w.t, own=own, root=np.where(m, w.root[safe], -1).astype(np.int32), code=np.where(m, w.code[safe] & GENE_MASK, -1),
            efrac=np.where(m, efrac[safe] * 255 if w.n else 0, 0).astype(np.uint8),
            mature=m & (size[safe] >= p.mature_size if w.n else False),
            food=(np.clip(w.foodmap / p.f_max, 0, 1) * 255).astype(np.uint8),
            mot=np.where(m, w.motility[safe] * 255, 0).astype(np.uint8),
            chemo=np.where(m, w.chemo[safe] * 255, 0).astype(np.uint8),
        )

    frames.append(snap())
    for _ in range(p.steps):
        n_before, ids_before = w.n, np.fromiter(groups.keys(), dtype=np.int64, count=len(groups))
        groups = w.step()
        rec.record(w, groups, n_before, ids_before)
        stats.append({**w.stats(groups), **gt.row(w, groups)})
        if w.t % every == 0 or not groups or w.t == p.steps:
            frames.append(snap())
        if w.t % 10 == 0 or not groups:
            progress(w.t / p.steps, w.t)
        if not groups:
            break
    stats = pd.DataFrame(stats)
    return dict(
        params=p, stats=stats, frames=frames, tables=rec.tables(w, stats),
        intervals=np.array(w.intervals).reshape(-1, 2),
        final_codes=[int(w.code[i]) for i in groups], extinct=not groups,
        final_motility=[float(w.motility[i]) for i in groups],
        final_chemo=[float(w.chemo[i]) for i in groups],
        regen_map=w.regen_map / max(p.regen, 1e-12),
        geno_samples=gt.samples, top_codes=[c for c, _ in gt.total.most_common(N_TOP)],
    )


# ====================================================================== GIF
# パレット: 0 背景 / 1 ヘッダ / 2 文字 / 3 薄い文字 / 8〜167 ルーツ(40系統×4) / 168〜199 エネルギー(16段×2) / 200〜203 成熟
N_FAM, IDX_ROOT, IDX_E, N_E, IDX_MAT = 40, 8, 168, 16, 200
# v4 追加: 204〜205 個体（白・境界）/ 236〜247 栄養(12段) / 248〜255 動きやすさ・走化性(8段)
IDX_ORG, IDX_FOOD, N_FOOD, IDX_MOT, N_MOT = 204, 236, 12, 248, 8
E_ANCHORS = np.array([(70, 15, 35), (170, 40, 50), (235, 110, 40), (250, 190, 60), (255, 245, 170)], float)


def _palette():
    pal = np.zeros((256, 3))
    pal[0], pal[1], pal[2], pal[3] = (14, 17, 30), (28, 33, 52), (240, 240, 245), (150, 156, 180)
    for f in range(N_FAM):
        h = (f * 0.618034) % 1
        for j, v in enumerate((0.95, 0.82, 0.70, 0.45)):  # 最後は「ほかの個体との境界」
            pal[IDX_ROOT + f * 4 + j] = np.array(colorsys.hsv_to_rgb(h, 0.7, v)) * 255
    t = np.linspace(0, 1, N_E) * (len(E_ANCHORS) - 1)
    lo = np.clip(np.floor(t).astype(int), 0, len(E_ANCHORS) - 2)
    grad = E_ANCHORS[lo] * (1 - (t - lo))[:, None] + E_ANCHORS[lo + 1] * (t - lo)[:, None]
    pal[IDX_E: IDX_E + N_E] = grad
    pal[IDX_E + N_E: IDX_E + 2 * N_E] = grad * 0.55
    pal[IDX_MAT: IDX_MAT + 4] = [(90, 170, 230), (255, 150, 40), (50, 95, 130), (150, 85, 20)]
    for k, h in enumerate(GENO_COLORS + [OTHER_COLOR]):
        rgb = np.array(_hex2rgb(h), float)
        pal[IDX_GENO + 2 * k], pal[IDX_GENO + 2 * k + 1] = rgb, rgb * 0.55
    pal[IDX_ORG], pal[IDX_ORG + 1] = (245, 245, 240), (150, 150, 150)
    for k in range(N_FOOD):  # 栄養：黒っぽい → 明るい緑
        t = k / (N_FOOD - 1)
        pal[IDX_FOOD + k] = (12 + 25 * t, 18 + 140 * t, 22 + 45 * t)
    for k in range(N_MOT):  # 動きやすさ：青（じっと）→ 赤（よく動く）
        t = k / (N_MOT - 1)
        pal[IDX_MOT + k] = (60 + 195 * t, 120 - 40 * t, 255 - 205 * t)
    return pal.clip(0, 255).astype(int).ravel().tolist()


def energy_gradient_css():
    t = np.linspace(0, 1, 5) * (len(E_ANCHORS) - 1)
    return ", ".join("#%02x%02x%02x" % tuple(int(v) for v in E_ANCHORS[int(i)]) for i in t)


def frame_index(fr, mode, top=None):
    own = fr["own"]
    m = own >= 0
    # ほかの個体と接している細胞＝境界（空きマスとの境目は背景色で見えるので含めない）
    edge = np.zeros_like(m)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(own, (-dy, -dx), axis=(0, 1))
        edge |= (nb >= 0) & (nb != own)
    edge &= m
    idx = np.zeros(own.shape, np.uint8)
    if mode == "genotype":
        code = fr["code"]
        tc = np.asarray(top if top else [-2], dtype=np.int64)
        order = np.argsort(tc)
        srt = tc[order]
        pos = np.clip(np.searchsorted(srt, code), 0, len(srt) - 1)
        k = np.where(m & (srt[pos] == code), order[pos], N_TOP)
        idx[m] = (IDX_GENO + 2 * k)[m]
        idx[edge] = (IDX_GENO + 2 * k + 1)[edge]
        return idx
    if mode in ("food", "motility", "chemo"):
        idx[:] = IDX_FOOD + fr["food"].astype(int) * (N_FOOD - 1) // 255
        if mode == "food":
            idx[m] = IDX_ORG
            idx[edge] = IDX_ORG + 1
        else:
            val = fr["mot"] if mode == "motility" else fr["chemo"]
            idx[m] = (IDX_MOT + val.astype(int) * (N_MOT - 1) // 255)[m]
        return idx
    if mode == "roots":
        base = IDX_ROOT + (fr["root"] * 7 % N_FAM) * 4
        idx[m] = (base + own % 3)[m]
        idx[edge] = (base + 3)[edge]
    elif mode == "energy":
        lv = fr["efrac"].astype(int) * (N_E - 1) // 255
        idx[m] = (IDX_E + lv)[m]
        idx[edge] = (IDX_E + N_E + lv)[edge]
    else:
        mat = fr["mature"]
        idx[m] = np.where(mat, IDX_MAT + 1, IDX_MAT)[m]
        idx[edge] = np.where(mat, IDX_MAT + 3, IDX_MAT + 2)[edge]
    return idx


def make_gif(res, mode, fps, px):
    stats = res["stats"].set_index("step")["pop"].to_dict()
    pal = _palette()
    L = res["params"].size
    W, header = L * px, 26
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    imgs = []
    for fr in res["frames"]:
        canvas = np.full((L * px + header, W), 1, np.uint8)
        canvas[header:] = np.repeat(np.repeat(frame_index(fr, mode, res.get("top_codes")), px, 0), px, 1)
        im = Image.fromarray(canvas, "P")
        im.putpalette(pal)
        ImageDraw.Draw(im).text((8, 5), f"Gen {fr['t']:>4d}   Pop {stats.get(fr['t'], 0):>4d}", fill=2, font=font)
        imgs.append(im)
    dur = [max(20, round(1000 / fps))] * len(imgs)
    dur[-1] = 2000
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=dur, loop=0, disposal=1)
    return buf.getvalue()


# ====================================================================== 体の形の測定
def grow_alone(code, p: Params, steps=60, seed=0):
    q = Params(**{**asdict(p), "n0": 0, "size": 48, "seed": seed, "grow_cost": 0.0})
    w = World(q)
    i = w._new(int(code), 0)
    c = w.L // 2
    for k in range(2 * p.donate):
        w.owner[c + k % 2, c + k // 2] = i
    for _ in range(steps):
        w.develop()
        w.tidy()
    mine = w.owner == i
    if not mine.any():
        return None
    n_empty = sum(np.roll(w.owner == -1, (-dy, -dx), axis=(0, 1)) for dy, dx in DIRS8)
    return dict(body=mine, size=int(mine.sum()), exposure=float((n_empty[mine] / 8).mean()))


def body_png(body, px=4):
    ys, xs = np.nonzero(body)
    crop = body[max(ys.min() - 2, 0): ys.max() + 3, max(xs.min() - 2, 0): xs.max() + 3]
    pad = np.zeros((max(crop.shape) + 2,) * 2, bool)
    oy, ox = (pad.shape[0] - crop.shape[0]) // 2, (pad.shape[1] - crop.shape[1]) // 2
    pad[oy: oy + crop.shape[0], ox: ox + crop.shape[1]] = crop
    img = np.where(pad, 30, 245).astype(np.uint8)
    return np.repeat(np.repeat(img, px, 0), px, 1)


def rule_name(code: int) -> str:
    b = "".join(str(k) for k in range(1, 9) if (code >> k) & 1)
    s = "".join(str(k) for k in range(9) if (code >> (9 + k)) & 1)
    return f"B{b}/S{s}"


# ====================================================================== 画面
st.title("アメーバの進化と繁殖")
st.markdown(
    "1マス＝1細胞、つながった細胞の集まり＝1個体。体の形は各個体の **B/S ルール（遺伝子）** で決まります。"
    "個体はアメーバのように動き、触れ合った相手と **自分の細胞を出し合って子を作り** ます（親は死にません）。"
    "体の **表面** から、接している空きマスの **栄養を食べ**、細胞の **維持**・**成長**・**移動** にエネルギーを使います。"
    "栄養は **食べると減り、少しずつ回復** します。回復の速さには **場所のムラ**（豊かな場所・貧しい場所）があります。"
    "**動きやすさ** と **走化性**（動くときに栄養の多い方を選ぶ性質）も親から子へ受け継がれ、進化します。"
)
with st.expander("🔬 くわしいしくみ"):
    st.markdown(
        """
**1世代の流れ**
1. **発生**：各細胞は確率 `p_dev` で自分のルールに従って更新される。自分の細胞だけを数え、
   S[n]=0 なら死に、体に接する空きマスで B[n]=1 なら新しい細胞になる（ただしエネルギーが足りる分だけ）。
   ちぎれた断片は死ぬ（いちばん大きいかたまりだけ残る）
2. **移動**：その個体の「動きやすさ」の確率で体ごと1マス動く（行き先が空いているときだけ）。動くと 細胞数 × `move_cost` のエネルギーを使う。
   動く方向は、「走化性」の確率で **栄養の多い方**（体を2マス先へずらした位置にある空きマスの栄養の合計が最大の方向）、それ以外は **ランダム**
3. **摂食と代謝**：表面の細胞は、接している空きマスから合計 `food` まで食べたい（接している空きマスに均等に割り振る）。
   空きマスの栄養が足りなければ、そこに接している細胞で分け合う。食べた分だけ栄養が減る。細胞1つにつき `maint` を払う
4. **生殖**：触れ合った2個体がどちらも成熟サイズ以上なら、確率 `p_mate` で、接触部分から `donate` 細胞ずつ出し合って子を作る。
   子の遺伝子は両親の一様交叉＋突然変異。親は体が縮むので、再生するまで次の生殖ができない
5. **死亡**：寿命・事故・餓死（エネルギーがマイナス）・体の崩壊
6. **栄養の回復**：空きマスの栄養が、その場所の回復速度ずつ回復する（上限 `f_max`）。
   回復速度は、なめらかなランダム模様（平均 `regen`）。ムラの強さ `patchiness` が大きいほど差が大きく、0 なら一様。
   「ムラの移動」をオンにすると、模様が一定の世代ごとに1マス右へずれる

**動きやすさ・走化性の遺伝**：最初の個体はランダム（0〜1）。子は両親の平均に小さな変異（標準偏差 0.05）を加えたものを受け継ぐ。
走化性が強いほどエネルギーを使う設定（`sense_cost`）もある（既定は 0）。

**B0 は使われない遺伝子**（空きマスが体に接していれば自分の細胞は1つ以上あるため）。ルール表記では省いています。
"""
    )
st.divider()

left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("⚙️ 設定")
    st.selectbox("プリセット", list(PRESETS), key="preset", on_change=apply_preset)
    st.caption(NOTES[st.session_state.preset])
    with st.form("form"):
        st.select_slider("栄養の回復速度（空きマス1つ・1世代あたり）", [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 2.0, 1000.0], key="p_regen",
                         format_func=lambda v: "無限" if v >= 1000 else f"{v:g}")
        st.select_slider("栄養のムラの強さ", [0.0, 0.5, 1.0, 1.5, 2.0], key="p_patchiness",
                         format_func=lambda v: "なし（一様）" if v == 0 else f"{v:g}",
                         help="1 なら、いちばん豊かな場所は平均の約3〜4倍、全体の1〜2割はほぼ回復しない")
        st.selectbox("ムラの移動", [0, 2, 5, 10, 20], key="p_drift_every",
                     format_func=lambda v: "動かない" if v == 0 else f"{v}世代ごとに1マス右へ")
        with st.expander("くわしい設定", expanded=False):
            st.markdown("**世界**")
            st.select_slider("世界の大きさ", [48, 64, 80, 96], key="p_size")
            st.slider("世代数", 100, 1500, step=50, key="p_steps")
            st.slider("初期個体数", 10, 200, key="p_n0")
            st.markdown("**エネルギー**")
            st.number_input("摂食量（表面の細胞1つあたり）", 0.0, 5.0, step=0.1, key="p_food")
            st.number_input("維持コスト（細胞1つあたり）", 0.0, 5.0, step=0.1, key="p_maint")
            st.number_input("成長コスト（新しい細胞1つあたり）", 0.0, 20.0, step=0.5, key="p_grow_cost")
            st.number_input("貯められるエネルギー（細胞1つあたり）", 0.5, 50.0, step=0.5, key="p_e_cap")
            st.number_input("生まれた子のエネルギー", 0.0, 50.0, step=1.0, key="p_e_child")
            st.markdown("**栄養**")
            st.number_input("1マスにたまる栄養の上限", 0.5, 1000.0, step=0.5, key="p_f_max",
                            help="栄養無限にするには、上限と回復速度をどちらも 1000 にします")
            st.slider("ムラの大きさ（豊かな場所の直径の目安・マス）", 4.0, 30.0, step=1.0, key="p_patch_scale")
            st.markdown("**走化性**")
            st.checkbox("走化性を遺伝・進化させる", key="p_evolve_chemotaxis",
                        help="オフにすると全員が下の「走化性（進化させない場合）」になります")
            st.slider("走化性（進化させない場合）", 0.0, 1.0, step=0.05, key="p_chemotaxis")
            st.number_input("走化性の変異の大きさ", 0.0, 0.5, step=0.01, key="p_chemo_sd")
            st.number_input("探るコスト（走化性1・細胞1つ・1世代あたり）", 0.0, 1.0, step=0.01, key="p_sense_cost")
            st.markdown("**動き**")
            st.checkbox("動きやすさを遺伝・進化させる", key="p_evolve_motility",
                        help="オフにすると全員が下の「移動確率」で動きます")
            st.number_input("動きやすさの変異の大きさ", 0.0, 0.5, step=0.01, key="p_motility_sd")
            st.number_input("移動コスト（1マス動くときの、細胞1つあたり）", 0.0, 2.0, step=0.01, key="p_move_cost")
            st.markdown("**体と生殖**")
            st.slider("親が差し出す細胞数", 1, 10, key="p_donate")
            st.slider("成熟サイズ（生殖できる最小の細胞数）", 3, 40, key="p_mature_size",
                      help="親が差し出す細胞数 × 2 より大きくしてください（子が生まれた時点で成熟しないように）")
            st.slider("体の大きさの上限", 20, 200, step=10, key="p_max_size")
            st.slider("細胞がルールで更新される確率", 0.05, 1.0, step=0.05, key="p_p_dev")
            st.slider("移動確率（動きやすさを進化させない場合）", 0.0, 1.0, step=0.05, key="p_p_move")
            st.slider("出会ったときの生殖確率", 0.05, 1.0, step=0.05, key="p_p_mate")
            st.markdown("**寿命と変異**")
            st.slider("寿命", 20, 500, step=10, key="p_lifespan")
            st.number_input("事故率", 0.0, 0.2, step=0.001, format="%.3f", key="p_accident")
            st.number_input("突然変異率（1ビットあたり）", 0.0, 0.2, step=0.005, format="%.3f", key="p_mutation")
            st.number_input("乱数シード（0 = 毎回ランダム）", 0, 2**31 - 1, key="p_seed")
        go = st.form_submit_button("▶ 計算スタート", type="primary", width="stretch")
    s = st.session_state
    est = s.p_steps * (s.p_size / 80) ** 2 * 0.03
    st.caption(f"計算時間の目安：約 {est:.0f}〜{est * 2:.0f} 秒")

with right:
    if go:
        kw = {k: st.session_state[f"p_{k}"] for k in BASE}
        kw["seed"] = int(kw["seed"]) or secrets.randbelow(2**31 - 1) + 1
        p = Params(**kw)
        bar = st.progress(0.0, text="計算中…")
        t0 = time.perf_counter()
        try:
            res = run_world(p, lambda f, g: bar.progress(min(f, 1.0), text=f"計算中… {g} / {p.steps} 世代"))
        except ValueError as e:
            bar.empty()
            st.error(f"設定エラー：{e}")
        else:
            elapsed = time.perf_counter() - t0
            bar.progress(1.0, text="分析用データを作成中…")
            meta = dict(created=f"{datetime.now(JST):%Y-%m-%d %H:%M}", last_step=int(res["stats"]["step"].iloc[-1]),
                        extinct=res["extinct"], elapsed=elapsed)
            s.zip = build_zip(res.pop("tables"), p, meta)
            bar.empty()
            s.res, s.gifs, s.elapsed = res, {}, elapsed

    res = s.res
    st.subheader("🎬 アニメーション")
    if res is None:
        st.info("左でプリセットを選んで「▶ 計算スタート」を押してください。")
    else:
        p = res["params"]
        c1, c2, c3 = st.columns([3, 2, 2])
        modes = {"genotype": "遺伝子型（多かった12種を色分け）", "chemo": "走化性（青＝ランダム／赤＝栄養の方へ）", "food": "栄養と個体（緑＝栄養の濃さ）", "motility": "動きやすさ（青＝じっと／赤＝よく動く）", "roots": "ルーツ（どの祖先の子孫か）", "energy": "エネルギー（満腹／空腹）", "mature": "成熟（生殖できる大きさか）"}
        mode = c1.selectbox("色分け", list(modes), format_func=modes.get, key="v_mode")
        speed = c2.select_slider("再生スピード", ["ゆっくり", "ふつう", "はやい"], value="ふつう", key="v_speed")
        size = c3.select_slider("GIFの大きさ", ["小", "中", "大"], value="中", key="v_size")
        fps = {"ゆっくり": 6, "ふつう": 12, "はやい": 24}[speed]
        px = max(2, {"小": 320, "中": 480, "大": 640}[size] // p.size)
        key = (mode, fps, px)
        if key not in s.gifs:
            with st.spinner("GIF を作成中…"):
                s.gifs[key] = make_gif(res, mode, fps, px)
                while len(s.gifs) > 4:
                    s.gifs.pop(next(iter(s.gifs)))
        gif = s.gifs[key]
        st.image(gif)
        if mode == "roots":
            st.caption("同じ色の系統＝同じ祖先の子孫。暗い線はほかの個体との境界です。")
        elif mode == "energy":
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px'>空腹<div style='flex:0 0 200px;height:12px;"
                f"border-radius:3px;background:linear-gradient(90deg,{energy_gradient_css()})'></div>満タン</div>",
                unsafe_allow_html=True)
        elif mode == "food":
            st.markdown("<span style='color:#25a043'>■</span> 栄養が多い空きマス　<span style='color:#1a2a20'>■</span> 食べ尽くされた空きマス　"
                        "<span style='color:#bbb'>■</span> 個体（灰色の線はほかの個体との境界）", unsafe_allow_html=True)
        elif mode == "motility":
            st.markdown("<span style='color:#3c78ff'>■</span> じっとしている（動く確率 0）　→　<span style='color:#ff5032'>■</span> よく動く（動く確率 1）"
                        "　／背景の緑＝栄養", unsafe_allow_html=True)
        elif mode == "chemo":
            st.markdown("<span style='color:#3c78ff'>■</span> ランダムな方向に動く（走化性 0）　→　<span style='color:#ff5032'>■</span> 栄養の多い方へ動く（走化性 1）"
                        "　／背景の緑＝栄養", unsafe_allow_html=True)
        elif mode == "genotype":
            st.markdown(genotype_legend(res), unsafe_allow_html=True)
        else:
            st.markdown(
                "<span style='color:#ff9628'>■</span> 成熟（生殖できる）　<span style='color:#5aaae6'>■</span> 未熟",
                unsafe_allow_html=True)
        name = f"{datetime.now(JST):%y%m%d}_ameba"
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ GIF", gif, f"{name}.gif", "image/gif", type="primary", width="stretch")
        d2.download_button("⬇️ 分析用データ（ZIP）", s.zip, f"{name}.zip", "application/zip", width="stretch",
                           help="README（しくみ・設定・列の説明）＋ 世代ごと・個体ごと・全世代×全個体・遺伝子型・栄養の地図の表（Parquet 形式）")
        st.caption(f"GIF {len(gif) / 1e6:.1f} MB・{len(res['frames'])} コマ／分析用データ {len(s.zip) / 1e6:.1f} MB／"
                   f"計算 {s.elapsed:.1f} 秒／乱数シード **{p.seed}**")

# ====================================================================== 結果
res = s.res
if res is not None:
    p, df = res["params"], res["stats"]
    st.divider()
    st.subheader("📊 結果")
    if res["extinct"]:
        st.error(f"💀 {int(df['step'].iloc[-1])} 世代目で全滅しました。栄養の回復を速くするか、シードを変えてみてください。")
    tail = df[df["pop"] > 0].tail(min(200, max(1, len(df) // 3)))
    deaths = tail[["d_life", "d_acc", "d_starve", "d_collapse"]].sum()
    iv = res["intervals"]
    late_iv = iv[iv[:, 0] >= df["step"].iloc[-1] - len(tail), 1] if len(iv) else np.array([])
    m = st.columns(4)
    m[0].metric("最後の個体数", int(df["pop"].iloc[-1]))
    m[1].metric("盤面の埋まり", f"{tail['occupancy'].mean():.0%}" if len(tail) else "-")
    m[2].metric("残っている栄養", f"{tail['food_level'].mean():.0%}" if len(tail) else "-", help="空きマスの栄養の平均（満タン＝100%）")
    m[3].metric("死因のうち餓死", f"{deaths['d_starve'] / max(deaths.sum(), 1):.0%}")
    m = st.columns(4)
    fc, fm = res["final_chemo"], res["final_motility"]
    m[0].metric("走化性（最後の平均）", f"{np.mean(fc):.2f}" if fc else "-", help="動くときに栄養の多い方を選ぶ確率。最初はランダム（平均 0.5 前後）")
    m[1].metric("動きやすさ（最後の平均）", f"{np.mean(fm):.2f}" if fm else "-", help="1世代に動く確率。最初はランダム（平均 0.5 前後）")
    rs = tail["rich_share"].mean() if len(tail) and tail["rich_share"].notna().any() else None
    m[2].metric("豊かな場所にいる割合", f"{rs:.0%}" if rs is not None else "-",
                help="細胞のうち、回復速度が上位25%の場所にいる割合。ランダムに散らばっていれば 25%。ムラなしの場合は測れません")
    m[3].metric("生殖の間隔（中央値）", f"{np.median(late_iv):.0f} 世代" if len(late_iv) else "-",
                help="同じ個体が前回の生殖から次の生殖までにかかった世代数。自然に生まれた「不応期」")
    st.caption(f"数値は最後の {len(tail)} 世代の平均です。")

    t1, t1b, t2, t2b, t3, t4, t5 = st.tabs(["個体数と死因", "🧭 栄養と動き", "遺伝子の変化", "🧬 遺伝子の多様性", "生殖の間隔", "体とエネルギー", "🔬 体の形をくらべる"])
    step = max(1, len(df) // 400)
    dfg = df.iloc[::step]
    with t1:
        ch = alt.Chart(dfg).mark_line().encode(x=alt.X("step:Q", title="世代"), y=alt.Y("pop:Q", title="個体数"))
        st.altair_chart(ch, width="stretch")
        lab = {"d_starve": "餓死", "d_collapse": "体の崩壊", "d_life": "寿命", "d_acc": "事故"}
        long = dfg.melt("step", list(lab), var_name="k", value_name="v")
        long["k"] = long["k"].map(lab)
        ch = alt.Chart(long).mark_area().encode(
            x=alt.X("step:Q", title="世代"), y=alt.Y("v:Q", stack="zero", title="死亡数／世代"),
            color=alt.Color("k:N", title="死因", sort=list(lab.values()),
                            scale=alt.Scale(domain=list(lab.values()), range=["#e45756", "#9d755d", "#bab0ac", "#4c78a8"])))
        st.altair_chart(ch, width="stretch")
    with t1b:
        a, b = st.columns(2)
        with a:
            st.markdown("**走化性と動きやすさの平均**（進化のようす）")
            long = dfg.melt("step", ["mean_chemotaxis", "mean_motility"], var_name="k", value_name="v").dropna()
            long["k"] = long["k"].map({"mean_chemotaxis": "走化性", "mean_motility": "動きやすさ"})
            st.altair_chart(alt.Chart(long).mark_line().encode(
                x=alt.X("step:Q", title="世代"), y=alt.Y("v:Q", title="平均", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("k:N", title=None, scale=alt.Scale(domain=["走化性", "動きやすさ"], range=["#e45756", "#4c78a8"]))),
                width="stretch")
            if df["rich_share"].notna().any():
                st.markdown("**豊かな場所（回復速度の上位25%）にいる細胞の割合**　点線＝ランダムに散らばった場合")
                rr = dfg[["step", "rich_share"]].dropna()
                st.altair_chart(alt.Chart(rr).mark_line(color="#2ca02c").encode(
                    x=alt.X("step:Q", title="世代"), y=alt.Y("rich_share:Q", title="割合", scale=alt.Scale(domain=[0, 1]),
                                                           axis=alt.Axis(format="%")))
                    + alt.Chart(pd.DataFrame({"y": [0.25]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q"),
                    width="stretch")
            st.markdown("**空きマスに残っている栄養**（満タン＝1）")
            st.altair_chart(alt.Chart(dfg).mark_line(color="#2ca02c").encode(
                x=alt.X("step:Q", title="世代"), y=alt.Y("food_level:Q", title="栄養", scale=alt.Scale(domain=[0, 1]))), width="stretch")
        with b:
            if res["final_chemo"]:
                st.markdown("**最後の世代の走化性 × 動きやすさ**（1点＝1個体）")
                sc = pd.DataFrame({"動きやすさ": res["final_motility"], "走化性": res["final_chemo"]})
                st.altair_chart(alt.Chart(sc).mark_circle(size=30, opacity=0.5, color="#e45756").encode(
                    x=alt.X("動きやすさ:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("走化性:Q", scale=alt.Scale(domain=[0, 1]))),
                    width="stretch")
                st.markdown("**最後の世代の走化性の分布**")
                h = pd.DataFrame({"走化性": res["final_chemo"]})
                st.altair_chart(alt.Chart(h).mark_bar(color="#e45756").encode(
                    x=alt.X("走化性:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="走化性（動くとき栄養の方を選ぶ確率）"),
                    y=alt.Y("count():Q", title="個体数")), width="stretch")
            if res["regen_map"].std() > 0:
                st.markdown("**栄養の回復速度の地図**（最後の世代。明るいほど速い）")
                rm = res["regen_map"]
                img = (np.clip(rm / max(rm.max(), 1e-9), 0, 1) * 255).astype(np.uint8)
                st.image(np.repeat(np.repeat(img, 4, 0), 4, 1), width=320)
        st.caption("走化性があると、栄養を食べ尽くした場所から豊かな場所へ向かえます。ムラが移動する世界では、豊かな場所を追いかける必要があります。")
    with t2:
        st.markdown("各遺伝子を **何割の個体が持っているか**。黄色＝ほぼ全員、紫＝ほぼ誰も持たない。"
                    "B[n]＝まわりに自分の細胞が n 個ある空きマスで育つ／S[n]＝まわりに自分の細胞が n 個でも生き残る。")
        hm = dfg.melt("step", BIT_NAMES, var_name="gene", value_name="freq").dropna()
        hm["s2"] = hm["step"] + step
        ch = alt.Chart(hm).mark_rect().encode(
            x=alt.X("step:Q", title="世代"), x2="s2:Q", y=alt.Y("gene:N", sort=BIT_NAMES, title="遺伝子"),
            color=alt.Color("freq:Q", title="保有率", scale=alt.Scale(scheme="viridis", domain=[0, 1])),
            tooltip=["step", "gene", alt.Tooltip("freq:Q", format=".0%")]).properties(height=420)
        st.altair_chart(ch, width="stretch")
        st.caption("コストが高いと B2〜B5 が消えやすい → 先端からだけ伸びる細長い体になる")
    with t2b:
        diversity_tab(res, df)
    with t3:
        if len(late_iv):
            h = pd.DataFrame({"間隔": np.clip(late_iv, 0, 80)})
            ch = alt.Chart(h).mark_bar().encode(x=alt.X("間隔:Q", bin=alt.Bin(step=2), title="前回の生殖からの世代数（80以上は80）"),
                                                y=alt.Y("count():Q", title="回数"))
            st.altair_chart(ch, width="stretch")
        else:
            st.info("生殖の記録がありません。")
    with t4:
        a, b = st.columns(2)
        with a:
            long = dfg.melt("step", ["mean_size", "max_size"], var_name="k", value_name="v").dropna()
            long["k"] = long["k"].map({"mean_size": "平均", "max_size": "最大"})
            st.markdown("**体の大きさ（細胞数）**")
            st.altair_chart(alt.Chart(long).mark_line().encode(x=alt.X("step:Q", title="世代"), y=alt.Y("v:Q", title="細胞数"),
                                                               color=alt.Color("k:N", title=None)), width="stretch")
        with b:
            st.markdown("**平均エネルギー／表面の割合**")
            st.altair_chart(alt.Chart(dfg).mark_line(color="#f58518").encode(
                x=alt.X("step:Q", title="世代"), y=alt.Y("mean_energy:Q", title="平均エネルギー")), width="stretch")
            st.altair_chart(alt.Chart(dfg).mark_line(color="#54a24b").encode(
                x=alt.X("step:Q", title="世代"), y=alt.Y("surface_ratio:Q", title="表面の割合", scale=alt.Scale(domain=[0, 1]))),
                width="stretch")
    with t5:
        st.markdown(
            "**進化したルール**と**最初のランダムなルール**で、子（生まれたての体）を**誰もいない空間で単独に60世代**育てて、"
            "体の形をくらべます（コストなし。ルールそのものの育ち方を見るため）。\n\n"
            "**露出度**＝各細胞のまわり8マスのうち空きマスの割合の平均。細長い・枝分かれした体ほど高い。\n\n"
            "💡 違いが見えやすいのは、「くわしい設定」で **成長コストや維持コストを変えてくらべたとき** です（コストが高いほど露出度が上がる傾向）。"
            "ランダムなルールはすかすかの形になりやすいので、参考程度に見てください。")
        if not res["final_codes"]:
            st.info("生き残った個体がいないので測れません。")
        elif st.button("体を育ててみる", type="primary"):
            rng = np.random.default_rng(p.seed)
            evo = rng.choice(res["final_codes"], size=min(16, len(res["final_codes"])), replace=False)
            rnd = [int((rng.random(N_BITS) < 0.5) @ (1 << np.arange(N_BITS))) for _ in range(16)]
            with st.spinner("育成中…"):
                out = {"進化したルール": [(c, grow_alone(c, p, seed=k)) for k, c in enumerate(evo)],
                       "最初のランダムなルール": [(c, grow_alone(c, p, seed=k)) for k, c in enumerate(rnd)]}
            for title, lst in out.items():
                ok = [(c, r) for c, r in lst if r]
                med = np.median([r["exposure"] for _, r in ok]) if ok else float("nan")
                st.markdown(f"#### {title}　露出度の中央値 **{med:.2f}**　（{len(lst) - len(ok)} 体は崩壊して消えた）")
                cols = st.columns(8)
                for j, (c, r) in enumerate(ok[:8]):
                    cols[j].image(body_png(r["body"]), caption=f"{rule_name(int(c))}\n露出度 {r['exposure']:.2f}・{r['size']}細胞")
