"""v5 走化性とムラのモデル：v4（有限な栄養）に「栄養の多い方へ動く性質（走化性）」と「栄養の場所のムラ」を加えた版

v4 からの変更点
- 走化性 chemo（0〜1）を個体ごとの性質にした
    - 動くとき、確率 chemo で「行き先の先にある空きマスの栄養が最も多い方向」を選ぶ（それ以外はランダムな方向）
    - 見る範囲：体を2マスずらした位置にある空きマスの栄養の合計（体の少し先を「におい」で感じるイメージ）
    - evolve_chemotaxis=True なら最初はランダム（0〜1）、子は両親の平均＋小さな変異（標準偏差 chemo_sd）
    - evolve_chemotaxis=False なら全員 chemotaxis
    - 探るコスト：毎世代 sense_cost × chemo × 細胞数 のエネルギーを使う（既定 0）
- 栄養のムラ：空きマスの栄養の回復速度を場所ごとに変える（平均は regen のまま）
    - patchiness=0 なら一様（v4 と同じ）。大きいほど豊かな場所と貧しい場所の差が大きい
    - patch_scale：ムラの大きさ（豊かな場所の直径の目安、マス）
    - drift_every>0 なら、その世代ごとにムラの模様が右へ1マスずれる（季節のように豊かな場所が移動する）

v4 の内容（v3 からの変更点）
- 栄養：各マスに栄養がたまっている（上限 f_max、最初は満タン）。空きマスでは毎世代 regen ずつ回復する
- 摂食：表面の細胞は、接している空きマスから合計 food まで食べたい。接している空きマスに均等に割り振る
    - 同じ空きマスを複数の細胞が食べようとして足りなければ、分け合う（取り合い）
    - 食べた分だけそのマスの栄養が減る。f_max と regen が十分大きければ v3 と同じになる
- 動きやすさ（1世代に動く確率）を個体ごとの性質にした
    - evolve_motility=True なら、最初はランダム（0〜1）、子は両親の平均＋小さな変異（標準偏差 motility_sd）
    - evolve_motility=False なら全員 p_move
- 移動コスト：1マス動くたびに move_cost × 細胞数 のエネルギーを使う

以下は v3 と同じ（エネルギー収支）
- 各個体はエネルギー E を持つ
- 摂食：体の「表面」（空きマスに接している自分の細胞）1つにつき毎世代 food を得る
- 維持コスト：細胞1つにつき毎世代 maint を消費
- 成長コスト：新しい細胞を1つ作るのに grow_cost を消費。手持ちが足りなければ作れない（育てられない）
- E がマイナスになると餓死。E は「細胞数 × e_cap」までしか貯められない
- 生まれた子は E = e_child から始まる（親のエネルギーは減らない。差し出した細胞そのものがコスト）
- 体の大きさの上限を 100 に引き上げ（固定の上限ではなく、コストで大きさが決まるかを見るため）
- 子が生まれた時点で成熟サイズに届かないよう 2×donate < mature_size をチェック

以下は v2 と同じ

- 1マス = 1細胞。8近傍でつながった同じ個体の細胞の集まり = 1個体
- 遺伝子 = B/S ルール（18bit）。各個体の体は「自分の細胞だけを数えた」自分のルールで発生・再生する
    - 自分の細胞：まわりの自分の細胞数 n について S[n]=0 なら（確率 p_dev で）死ぬ
    - 体に接する空きマス：そこから見た自分の細胞数 n について B[n]=1 なら（確率 p_dev で）自分の細胞になる
    - 体の大きさは max_size が上限。ちぎれた断片は死ぬ（いちばん大きいかたまりだけ残る）
- 個体はアメーバのように確率 p_move で1マス平行移動する（移動先が空いているときだけ）
- 体が接触した2個体が、どちらも成熟サイズ mature_size 以上なら、確率 p_mate で有性生殖
    - 両親はそれぞれ接触部分から donate 個の細胞を差し出し、それが子の体になる
    - 子の遺伝子は両親の一様交叉＋突然変異
    - 親は死なないが体が縮むので、成熟サイズまで再生しないと次の生殖ができない（＝自然な不応期）
- 死因：寿命・事故・体の崩壊（細胞が0になる）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

N_BITS = 18
FULL = (1 << N_BITS) - 1
DIRS8 = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])
BIT_NAMES = [f"B{k}" for k in range(9)] + [f"S{k}" for k in range(9)]
FATES = {0: "alive", 1: "lifespan", 2: "accident", 3: "starvation", 4: "collapse"}  # 個体の記録用（死因コード）
_CAUSE_CODE = {"d_life": 1, "d_acc": 2, "d_starve": 3, "d_collapse": 4}
_W = (1 << np.arange(N_BITS)).astype(np.int64)
STRUCT8 = np.ones((3, 3), dtype=int)


@dataclass
class Params:
    size: int = 80
    n0: int = 100  # 初期個体数
    seed_cells: int = 6  # 初期個体の細胞数
    donate: int = 3  # 生殖で親1体が差し出す細胞数
    mature_size: int = 12  # 生殖できる最小の体の大きさ
    max_size: int = 100  # 体の大きさの上限
    p_dev: float = 0.3  # 1世代に各細胞が発生ルールで更新される確率
    p_move: float = 0.5
    p_mate: float = 0.3
    extra_refractory: int = 0  # 外から与える不応期（比較用。0 = なし）
    lifespan: int = 150
    accident: float = 0.005
    food: float = 1.0  # 表面の細胞1つあたりの摂食量
    maint: float = 0.5  # 細胞1つあたりの維持コスト
    grow_cost: float = 3.0  # 新しい細胞1つを作るコスト
    e_cap: float = 5.0  # 細胞1つあたりに貯められるエネルギー
    e_init: float = 10.0  # 初期個体のエネルギー
    e_child: float = 5.0  # 生まれた子のエネルギー
    f_max: float = 5.0  # 1マスにたまる栄養の上限
    regen: float = 0.2  # 空きマスの栄養が1世代に回復する量
    evolve_motility: bool = True  # 動きやすさを遺伝・進化させるか
    motility_sd: float = 0.05  # 動きやすさの変異の大きさ
    move_cost: float = 0.05  # 1マス動くときの、細胞1つあたりのコスト
    chemotaxis: float = 0.0  # 走化性（進化させない場合の値）
    evolve_chemotaxis: bool = True  # 走化性を遺伝・進化させるか
    chemo_sd: float = 0.05  # 走化性の変異の大きさ
    sense_cost: float = 0.0  # 探るコスト（走化性 1・細胞1つあたり・1世代あたり）
    patchiness: float = 0.0  # 栄養の回復速度のムラの強さ（0 = 一様）
    patch_scale: float = 12.0  # ムラの大きさ（マス）
    drift_every: int = 0  # >0 ならこの世代ごとにムラが1マス移動する
    mutation: float = 0.01
    steps: int = 1000
    seed: int = 0
    gif_every: int = 0  # >0 ならこの間隔で盤面を記録


@dataclass
class Result:
    params: Params
    stats: list
    frames: list = field(default_factory=list)  # (step, owner, ルーツの盤面) のスナップショット
    intervals: list = field(default_factory=list)  # (step, 生殖間隔)
    final_codes: list = field(default_factory=list)  # 最後に生きていた個体の遺伝子
    final_sizes: list = field(default_factory=list)


def rule_name(code: int) -> str:
    b = "".join(str(k) for k in range(9) if (code >> k) & 1)
    s = "".join(str(k) for k in range(9) if (code >> (9 + k)) & 1)
    return f"B{b}/S{s}"


class World:
    def __init__(self, p: Params):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        L = p.size
        self.L = L
        self.owner = np.full((L, L), -1, dtype=np.int64)
        cap = 200000
        self.code = np.zeros(cap, dtype=np.int64)
        self.age = np.zeros(cap, dtype=np.int64)
        self.alive = np.zeros(cap, dtype=bool)
        self.root = np.zeros(cap, dtype=np.int64)  # 初期個体のどれの子孫か（色分け用）
        self.last_mate = np.full(cap, -1, dtype=np.int64)
        self.n = 0
        self.t = 0
        self.intervals: list = []
        self.ev = dict(births=0, d_life=0, d_acc=0, d_starve=0, d_collapse=0)
        self.energy = np.zeros(cap, dtype=float)
        self.motility = np.zeros(cap, dtype=float)
        self.chemo = np.zeros(cap, dtype=float)
        # 個体の記録（分析用）。世代 g = その世代の処理が終わった時点の w.t
        self.parent = np.full((cap, 2), -1, dtype=np.int64)  # 両親の id（初期個体は -1）
        self.birth_t = np.zeros(cap, dtype=np.int64)  # 生まれた世代（初期個体は 0）
        self.death_t = np.full(cap, -1, dtype=np.int64)  # 死んだ世代（生きていれば -1）
        self.fate = np.zeros(cap, dtype=np.int8)  # FATES のコード
        self.n_children = np.zeros(cap, dtype=np.int64)
        self.init_age = np.zeros(cap, dtype=np.int64)  # 開始時の年齢（初期個体だけ 0 以外）
        self.birth_regen = np.full(cap, np.nan)  # 生まれた場所の回復速度（平均＝1 の相対値、体の平均）
        self.death_regen = np.full(cap, np.nan)  # 死んだ場所の回復速度（同上。崩壊死は記録なし）
        self.moved = np.zeros(cap, dtype=bool)  # 直近の世代に動いたか
        self.foodmap = np.full((L, L), p.f_max, dtype=float)
        self.intake = np.zeros(cap, dtype=float)  # 直近の世代に食べた量（集計用）
        if 2 * p.donate >= p.mature_size:
            raise ValueError("2×donate は mature_size 未満にしてください（子が生まれた時点で成熟してしまうため）")
        self._make_regen_map()
        self._init()

    def _make_regen_map(self):
        """場所ごとの栄養の回復速度。なめらかなランダム模様で、平均が regen になるようにする。"""
        p, L = self.p, self.L
        if p.patchiness <= 0:
            self.regen_map = np.full((L, L), p.regen, dtype=float)
            self.rich = None
            return
        rng = np.random.default_rng(p.seed + 7919)  # 個体の乱数とは別系統（同じ seed なら同じ模様）
        z = ndimage.gaussian_filter(rng.standard_normal((L, L)), sigma=p.patch_scale / 2, mode="wrap")
        z = (z - z.mean()) / (z.std() + 1e-12)
        pattern = np.clip(1 + p.patchiness * z, 0, None)
        pattern /= pattern.mean()
        self.regen_map = p.regen * pattern
        self.rich = self.regen_map >= np.quantile(self.regen_map, 0.75)  # 豊かな場所（上位25%）

    def _rel_regen(self, flat):
        """細胞の集まり（flat index）がいる場所の回復速度の平均（全体の平均＝1）"""
        return float(self.regen_map.ravel()[flat].mean() / max(self.p.regen, 1e-12)) if len(flat) else np.nan

    def _kill(self, i, cause, flat=None):
        self.alive[i] = False
        self.ev[cause] += 1
        self.death_t[i] = self.t + 1
        self.fate[i] = _CAUSE_CODE[cause]
        if flat is not None and len(flat):
            self.death_regen[i] = self._rel_regen(flat)

    # ---------------------------------------------------------------- 初期化
    def _new(self, code, root):
        i = self.n
        self.n += 1
        self.code[i], self.root[i], self.alive[i] = code, root, True
        self.age[i], self.last_mate[i] = 0, -1
        self.birth_t[i] = self.t + 1
        self.energy[i] = self.p.e_child
        self.motility[i] = self.p.p_move
        self.chemo[i] = self.p.chemotaxis
        return i

    def _init(self):
        p, rng, L = self.p, self.rng, self.L
        made = 0
        for _ in range(p.n0 * 50):
            if made >= p.n0:
                break
            cy, cx = rng.integers(0, L, 2)
            ys, xs = (cy + np.arange(-2, 3)[:, None]) % L, (cx + np.arange(-2, 3)[None, :]) % L
            if (self.owner[ys, xs] != -1).any():
                continue
            # 中心から外へランダムに広げて seed_cells 個のつながった細胞を作る
            cells = {(0, 0)}
            while len(cells) < p.seed_cells:
                y, x = list(cells)[rng.integers(len(cells))]
                d = DIRS8[rng.integers(8)]
                ny, nx = y + d[0], x + d[1]
                if abs(ny) <= 1 and abs(nx) <= 1:
                    cells.add((ny, nx))
            code = int((rng.random(N_BITS) < 0.5).astype(np.int64) @ _W)
            i = self._new(code, made)
            self.age[i] = rng.integers(0, p.lifespan // 2)
            self.energy[i] = p.e_init
            self.motility[i] = rng.random() if p.evolve_motility else p.p_move
            self.chemo[i] = rng.random() if p.evolve_chemotaxis else p.chemotaxis
            for y, x in cells:
                self.owner[(cy + y) % L, (cx + x) % L] = i
            self.birth_t[i], self.init_age[i] = 0, self.age[i]
            self.birth_regen[i] = self._rel_regen(np.flatnonzero(self.owner.ravel() == i))
            made += 1

    # ---------------------------------------------------------------- 補助
    def _cells_by_owner(self):
        flat = np.flatnonzero(self.owner.ravel() >= 0)
        o = self.owner.ravel()[flat]
        order = np.argsort(o, kind="stable")
        flat, o = flat[order], o[order]
        ids, starts = np.unique(o, return_index=True)
        groups = np.split(flat, starts[1:])
        return dict(zip(ids.tolist(), groups))

    def _unwrap(self, flat):
        L = self.L
        ys, xs = flat // L, flat % L
        dy = (ys - ys[0] + L // 2) % L - L // 2
        dx = (xs - xs[0] + L // 2) % L - L // 2
        return ys, xs, dy - dy.min(), dx - dx.min()

    def _keep_largest(self, i, flat):
        """個体 i の細胞のうち、最大の連結成分だけ残す。残った細胞の flat index を返す。"""
        if len(flat) <= 1:
            return flat
        ys, xs, ry, rx = self._unwrap(flat)
        m = np.zeros((ry.max() + 1, rx.max() + 1), dtype=bool)
        m[ry, rx] = True
        lab, k = ndimage.label(m, structure=STRUCT8)
        if k <= 1:
            return flat
        cl = lab[ry, rx]
        best = np.bincount(cl)[1:].argmax() + 1
        drop = cl != best
        self.owner[ys[drop], xs[drop]] = -1
        return flat[~drop]

    # ---------------------------------------------------------------- 1. 発生（自分のルールで体が変化）
    def develop(self):
        p, rng, L = self.p, self.rng, self.L
        own = self.owner
        nb = np.stack([np.roll(own, (-dy, -dx), axis=(0, 1)) for dy, dx in DIRS8])  # (8,L,L)
        occupied = own >= 0
        code_here = np.where(occupied, self.code[np.maximum(own, 0)], 0)
        # 自分の細胞：まわりの「自分の細胞」の数で生存判定
        n_self = (nb == own[None]).sum(axis=0)
        s_ok = (code_here >> (9 + n_self)) & 1
        die = occupied & (s_ok == 0) & (rng.random((L, L)) < p.p_dev)
        # 空きマス：となりの各個体について、その個体の細胞数で誕生判定
        cnt = (nb[:, None] == nb[None, :]).sum(axis=0)  # (8,L,L) 各スロットの個体が何マスあるか
        nb_code = self.code[np.maximum(nb, 0)]
        qual = (nb >= 0) & (((nb_code >> cnt) & 1) == 1) & (~occupied)[None]
        key = np.where(qual, rng.random(qual.shape), -1.0)
        k = key.argmax(axis=0)
        has = qual.any(axis=0) & (rng.random((L, L)) < p.p_dev)
        by, bx = np.nonzero(has)
        who = nb[k[by, bx], by, bx]
        # 体の大きさの上限
        size = np.bincount(own[occupied], minlength=self.n)
        size_after_death = size - np.bincount(own[die], minlength=self.n)
        room = np.maximum(p.max_size - size_after_death, 0)
        if p.grow_cost > 0:  # エネルギーが足りる分しか育てられない
            afford = np.floor(np.maximum(self.energy[: self.n], 0) / p.grow_cost).astype(np.int64)
            room = np.minimum(room, afford)
        order = rng.permutation(len(who))
        who_o = who[order]
        srt = np.argsort(who_o, kind="stable")
        ws = who_o[srt]
        first = np.searchsorted(ws, ws, side="left")
        rank = np.empty(len(ws), dtype=np.int64)
        rank[srt] = np.arange(len(ws)) - first
        keep = rank < room[who_o]
        sel = order[keep]
        own[die] = -1
        own[by[sel], bx[sel]] = who[sel]
        self.energy[: self.n] -= p.grow_cost * np.bincount(who[sel], minlength=self.n)[: self.n]

    # ---------------------------------------------------------------- 2. 連結性の整理＋崩壊死
    def tidy(self):
        groups = self._cells_by_owner()
        for i in np.flatnonzero(self.alive[: self.n]):
            if i not in groups:
                self._kill(i, "d_collapse")
            else:
                groups[i] = self._keep_largest(i, groups[i])
        return groups

    # ---------------------------------------------------------------- 3. 移動
    def move(self, groups):
        p, rng, L = self.p, self.rng, self.L
        self.moves = self.chemo_moves = 0
        self.moved[np.fromiter(groups.keys(), dtype=np.int64, count=len(groups))] = False
        sensed = np.where(self.owner < 0, self.foodmap, 0.0)  # 空きマスの栄養だけが感じられる
        for i in rng.permutation(list(groups)):
            if rng.random() >= self.motility[i]:
                continue
            flat = groups[i]
            ys, xs = flat // L, flat % L
            if rng.random() < self.chemo[i]:
                # 走化性：行ける方向のうち、体を2マス先へずらした位置の栄養が最も多い方向へ
                best, best_score = None, -1.0
                for k in rng.permutation(8):
                    d = DIRS8[k]
                    tgt = self.owner[(ys + d[0]) % L, (xs + d[1]) % L]
                    if not np.all((tgt == -1) | (tgt == i)):
                        continue
                    score = sensed[(ys + 2 * d[0]) % L, (xs + 2 * d[1]) % L].sum()
                    if score > best_score:
                        best, best_score = d, score
                if best is None:
                    continue
                d = best
                self.chemo_moves += 1
            else:
                d = DIRS8[rng.integers(8)]
            ty, tx = (ys + d[0]) % L, (xs + d[1]) % L
            tgt = self.owner[ty, tx]
            if np.all((tgt == -1) | (tgt == i)):
                self.owner[ys, xs] = -1
                self.owner[ty, tx] = i
                groups[i] = ty * L + tx
                self.energy[i] -= p.move_cost * len(flat)
                self.moves += 1
                self.moved[i] = True

    # ---------------------------------------------------------------- 4. 生殖（細胞の分与）
    def _donate_cells(self, a, b, flat_a):
        """a の細胞のうち b に接している所から、a の体の中を広がって donate 個を選ぶ"""
        L, c = self.L, self.p.donate
        cells = set(flat_a.tolist())
        front = []
        for f in flat_a.tolist():
            y, x = divmod(f, L)
            if any(self.owner[(y + dy) % L, (x + dx) % L] == b for dy, dx in DIRS8):
                front.append(f)
        if not front:
            return []
        self.rng.shuffle(front)
        chosen, seen, queue = [], set(front), list(front)
        while queue and len(chosen) < c:
            f = queue.pop(0)
            chosen.append(f)
            y, x = divmod(f, L)
            for dy, dx in DIRS8:
                g = ((y + dy) % L) * L + (x + dx) % L
                if g in cells and g not in seen:
                    seen.add(g)
                    queue.append(g)
        return chosen

    def mate(self, groups):
        p, rng, L = self.p, self.rng, self.L
        own = self.owner
        keys = []
        for dy, dx in DIRS8[4:]:
            nb = np.roll(own, (-dy, -dx), axis=(0, 1))
            m = (own >= 0) & (nb >= 0) & (own != nb)
            a, b = own[m], nb[m]
            keys.append(np.minimum(a, b) * 10**7 + np.maximum(a, b))
        keys = np.unique(np.concatenate(keys))
        if len(keys) == 0:
            return groups
        u, v = keys // 10**7, keys % 10**7
        size = {i: len(f) for i, f in groups.items()}
        ok = np.array([size.get(a, 0) >= p.mature_size and size.get(b, 0) >= p.mature_size for a, b in zip(u, v)])
        if p.extra_refractory > 0:
            rest_u = (self.last_mate[u] >= 0) & (self.t - self.last_mate[u] <= p.extra_refractory)
            rest_v = (self.last_mate[v] >= 0) & (self.t - self.last_mate[v] <= p.extra_refractory)
            ok &= ~rest_u & ~rest_v
        ok &= rng.random(len(keys)) < p.p_mate
        mated = set()
        for j in rng.permutation(np.flatnonzero(ok)):
            a, b = int(u[j]), int(v[j])
            if a in mated or b in mated:
                continue
            da = self._donate_cells(a, b, groups[a])
            db = self._donate_cells(b, a, groups[b])
            if len(da) < p.donate or len(db) < p.donate:
                continue
            take = rng.random(N_BITS) < 0.5
            ca, cb = int(self.code[a]), int(self.code[b])
            mask = int(take.astype(np.int64) @ _W)
            child = (ca & mask) | (cb & ~mask & FULL)
            child ^= int((rng.random(N_BITS) < p.mutation).astype(np.int64) @ _W)
            k = self._new(child, self.root[a] if rng.random() < 0.5 else self.root[b])
            if p.evolve_motility:
                mo = (self.motility[a] + self.motility[b]) / 2 + rng.normal(0, p.motility_sd)
                self.motility[k] = float(np.clip(mo, 0.0, 1.0))
            if p.evolve_chemotaxis:
                ch = (self.chemo[a] + self.chemo[b]) / 2 + rng.normal(0, p.chemo_sd)
                self.chemo[k] = float(np.clip(ch, 0.0, 1.0))
            self.last_mate[k] = self.t
            cf = np.array(da + db)
            own.ravel()[cf] = k
            self.parent[k] = (a, b)
            self.n_children[a] += 1
            self.n_children[b] += 1
            self.birth_regen[k] = self._rel_regen(cf)
            for par in (a, b):
                if self.last_mate[par] >= 0:
                    self.intervals.append((self.t, self.t - self.last_mate[par]))
                self.last_mate[par] = self.t
                rest = groups[par][own.ravel()[groups[par]] == par]
                groups[par] = self._keep_largest(par, rest)
                if len(groups[par]) == 0:
                    self._kill(par, "d_collapse")
                    del groups[par]
            groups[k] = self._keep_largest(k, cf)
            mated.update((a, b))
            self.ev["births"] += 1
        return groups

    # ---------------------------------------------------------------- 5. 死亡・加齢
    def die_and_age(self, groups):
        p, rng = self.p, self.rng
        for i in list(groups):
            cause = None
            if self.age[i] >= p.lifespan:
                cause = "d_life"
            elif self.energy[i] < 0:
                cause = "d_starve"
            elif rng.random() < p.accident:
                cause = "d_acc"
            if cause:
                self.owner.ravel()[groups[i]] = -1
                self._kill(i, cause, groups[i])
                del groups[i]
        ids = np.array(list(groups), dtype=np.int64)
        self.age[ids] += 1
        return groups

    # ---------------------------------------------------------------- 代謝（摂食と維持コスト）
    def metabolize(self, groups):
        """有限な栄養を食べる。各細胞は接している空きマスに food を均等に割り振って要求し、
        空きマスは自分の栄養で足りる分だけ（足りなければ比例配分で）応える。"""
        p = self.p
        own = self.owner
        occ = own >= 0
        emp = ~occ
        contact = np.stack([occ & np.roll(emp, (-dy, -dx), axis=(0, 1)) for dy, dx in DIRS8])  # (8,L,L)
        m = contact.sum(axis=0)
        q = np.where(m > 0, p.food / np.maximum(m, 1), 0.0)  # 1接触あたりの要求量
        demand = np.zeros_like(q)
        for d, (dy, dx) in enumerate(DIRS8):
            demand += np.roll(q * contact[d], (dy, dx), axis=(0, 1))
        F = self.foodmap
        served = np.where(demand > 0, np.minimum(1.0, F / np.maximum(demand, 1e-12)), 0.0)
        got = np.zeros_like(q)
        for d, (dy, dx) in enumerate(DIRS8):
            got += contact[d] * q * np.roll(served, (-dy, -dx), axis=(0, 1))
        self.foodmap = F - demand * served
        size = np.bincount(own[occ], minlength=self.n)
        intake = np.bincount(own[occ], weights=got[occ], minlength=self.n)
        ids = np.array(list(groups), dtype=np.int64)
        self.intake[ids] = intake[ids]
        e = self.energy[ids] + intake[ids] - (p.maint + p.sense_cost * self.chemo[ids]) * size[ids]
        self.energy[ids] = np.minimum(e, p.e_cap * size[ids])

    def regrow(self):
        emp = self.owner < 0
        self.foodmap[emp] = np.minimum(self.foodmap[emp] + self.regen_map[emp], self.p.f_max)
        if self.p.drift_every > 0 and self.rich is not None and (self.t + 1) % self.p.drift_every == 0:
            self.regen_map = np.roll(self.regen_map, 1, axis=1)
            self.rich = np.roll(self.rich, 1, axis=1)

    def _surface(self):
        """各個体の「表面」= 空きマスに接している自分の細胞の数"""
        own = self.owner
        touch_empty = np.zeros(own.shape, dtype=bool)
        for dy, dx in DIRS8:
            touch_empty |= np.roll(own, (-dy, -dx), axis=(0, 1)) == -1
        return np.bincount(own[(own >= 0) & touch_empty], minlength=self.n)

    def step(self):
        self.ev = dict(births=0, d_life=0, d_acc=0, d_starve=0, d_collapse=0)
        self.develop()
        groups = self.tidy()
        self.move(groups)
        self.metabolize(groups)
        groups = self.mate(groups)
        groups = self.die_and_age(groups)
        self.regrow()
        self.t += 1
        return groups

    def snapshot(self):
        own = self.owner.copy()
        return self.t, own, np.where(own >= 0, self.root[np.maximum(own, 0)], -1)

    def stats(self, groups):
        ids = np.array(list(groups), dtype=np.int64)
        row = {"step": self.t, "pop": len(ids), **self.ev}
        if len(ids):
            sizes = np.array([len(groups[i]) for i in ids])
            row["mean_size"] = float(sizes.mean())
            row["max_size"] = int(sizes.max())
            row["occupancy"] = float(sizes.sum() / self.L**2)
            row["mean_energy"] = float(self.energy[ids].mean())
            surf = self._surface()
            row["surface_ratio"] = float((surf[ids] / np.maximum(sizes, 1)).mean())
            row["mature_frac"] = float((sizes >= self.p.mature_size).mean())
            bits = (self.code[ids][:, None] >> np.arange(N_BITS)) & 1
            for nme, f in zip(BIT_NAMES, bits.mean(axis=0)):
                row[nme] = float(f)
            row["roots"] = int(len(np.unique(self.root[ids])))
            row["mean_motility"] = float(self.motility[ids].mean())
            row["intake_per_cell"] = float(self.intake[ids].sum() / max(sizes.sum(), 1))
            row["moves"] = int(getattr(self, "moves", 0))
            row["mean_chemotaxis"] = float(self.chemo[ids].mean())
            row["chemo_moves"] = int(getattr(self, "chemo_moves", 0))
            occ = self.owner >= 0
            row["rich_share"] = float(self.rich[occ].mean()) if self.rich is not None and occ.any() else np.nan
        emp = self.owner < 0
        row["food_level"] = float(self.foodmap[emp].mean() / self.p.f_max) if emp.any() else 0.0
        return row


def simulate(p: Params) -> Result:
    w = World(p)
    groups = w.tidy()
    res = Result(p, [w.stats(groups)])
    for _ in range(p.steps):
        if p.gif_every and w.t % p.gif_every == 0:
            res.frames.append(w.snapshot())
        groups = w.step()
        res.stats.append(w.stats(groups))
        if not groups:
            break
    if p.gif_every:
        res.frames.append(w.snapshot())
    res.intervals = w.intervals
    res.final_codes = [int(w.code[i]) for i in groups]
    res.final_sizes = [len(groups[i]) for i in groups]
    return res


def grow_alone(code: int, p: Params, steps: int = 80, seed: int = 0):
    """遺伝子型→表現型の測定：誰もいない空間で、生まれたての子（2×donate 細胞）を単独で育てる。

    戻り値: dict(sizes=各世代の大きさ, t_mature=成熟サイズに届いた世代 or None,
                 surface50=50細胞以上になった最初の世代の「表面の割合」 or None,
                 surface_end=最後の世代の「表面の割合」)
    「表面の割合」= 空きマスに接している細胞 / 全細胞。細長い・枝分かれした体ほど大きい。
    コストや死亡は無し。純粋に「ルールが体をどう育てるか」だけを見る。
    """
    q = Params(**{**p.__dict__, "n0": 0, "size": 48, "seed": seed, "grow_cost": 0.0})
    w = World(q)
    i = w._new(code, 0)
    c = w.L // 2
    for k in range(2 * p.donate):  # 子の形：接触面から伸びた2列
        w.owner[c + k % 2, c + k // 2] = i
    sizes, t_mature, surface50 = [], None, None
    for t in range(steps):
        w.develop()
        groups = w.tidy()
        n = len(groups.get(i, []))
        sizes.append(n)
        if n == 0:
            break
        if t_mature is None and n >= p.mature_size:
            t_mature = t + 1
        if surface50 is None and n >= 50:
            surface50 = float(w._surface()[i] / n)
    n = sizes[-1] if sizes else 0
    surface_end = float(w._surface()[i] / n) if n else None
    return dict(sizes=sizes, t_mature=t_mature, surface50=surface50, surface_end=surface_end)
