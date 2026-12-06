"""分析用データの記録と書き出し（Parquet＋README を ZIP にまとめる）

使い方（app.py の run_world から）
    rec = Recorder(w, groups)      # 世代 0 を記録
    groups = w.step(); rec.record(w, groups, n_before, ids_before)   # 毎世代
    tables = rec.tables(w, extra)  # DataFrame の辞書
    data = build_zip(tables, params, meta)
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from foraging_model import BIT_NAMES, FATES

AI_GUIDE = Path(__file__).with_name("ai_guide.md")  # ZIP には「生成AIへの頼み方.md」として入れる
GUIDE_NAME = "生成AIへの頼み方.md"
GENE_MASK = ((1 << 18) - 1) & ~1  # B0 は使われない遺伝子なので区別しない


def rule_name(code: int) -> str:
    b = "".join(str(k) for k in range(1, 9) if (code >> k) & 1)
    s = "".join(str(k) for k in range(9) if (code >> (9 + k)) & 1)
    return f"B{b}/S{s}"


# ====================================================================== 記録
class Recorder:
    """毎世代、生きている全個体の状態（timeline）と、世代ごとの追加の集計を記録する。"""

    def __init__(self, w, groups):
        self.L = w.L
        self.regen0 = w.regen_map.copy() / max(w.p.regen, 1e-12)  # 最初の回復速度の地図（平均＝1）
        self.rich_thr = float(np.quantile(self.regen0, 0.75)) if w.rich is not None else np.inf
        self.chunks = []
        self.gen_rows = []
        self.record(w, groups, w.n, None)

    def record(self, w, groups, n_before, ids_before):
        g = w.t
        ids = np.fromiter(groups.keys(), dtype=np.int64, count=len(groups))
        ids.sort()
        # その世代に生まれた子の親 → 生殖した個体
        kids = np.arange(n_before, w.n)
        kids = kids[w.birth_t[kids] == g] if g > 0 else kids[:0]
        parents = w.parent[kids].ravel()
        row = {"step": g}
        if len(ids):
            own = w.owner
            occ = own >= 0
            o = own[occ]
            ys, xs = np.nonzero(occ)
            n = w.n
            size = np.bincount(o, minlength=n)
            ang = 2 * np.pi / self.L
            cy = np.arctan2(np.bincount(o, np.sin(ys * ang), n), np.bincount(o, np.cos(ys * ang), n)) / ang % self.L
            cx = np.arctan2(np.bincount(o, np.sin(xs * ang), n), np.bincount(o, np.cos(xs * ang), n)) / ang % self.L
            reg = np.bincount(o, w.regen_map[occ], n) / np.maximum(size, 1) / max(w.p.regen, 1e-12)
            surf = w._surface()
            self.chunks.append(dict(
                step=np.full(len(ids), g, np.int32), id=ids.astype(np.int32),
                size=size[ids].astype(np.int16), surface=surf[ids].astype(np.int16),
                energy=w.energy[ids].astype(np.float32), intake=w.intake[ids].astype(np.float32) if g > 0 else np.zeros(len(ids), np.float32),
                age=w.age[ids].astype(np.int16), x=cx[ids].astype(np.float32), y=cy[ids].astype(np.float32),
                local_regen=reg[ids].astype(np.float32),
                moved=w.moved[ids] if g > 0 else np.zeros(len(ids), bool),
                mated=np.isin(ids, parents), newborn=w.birth_t[ids] == g,
            ))
            ch, mo, sz = w.chemo[ids], w.motility[ids], size[ids]
            for nm, v in (("chemotaxis", ch), ("motility", mo)):
                q = np.quantile(v, [0.25, 0.5, 0.75])
                row.update({f"{nm}_sd": float(v.std()), f"{nm}_q25": q[0], f"{nm}_median": q[1], f"{nm}_q75": q[2]})
            row["size_sd"] = float(sz.std())
            row["energy_sd"] = float(w.energy[ids].std())
        # 選択差：その世代に生殖した親の平均 − その世代の始めにいた全個体の平均
        if ids_before is not None and len(ids_before) and len(parents):
            for nm, arr in (("chemotaxis", w.chemo), ("motility", w.motility)):
                row[f"selection_{nm}"] = float(arr[parents].mean() - arr[ids_before].mean())
            row["n_parents"] = int(len(np.unique(parents)))
        # 場所別の誕生・死亡（豊かな場所＝回復速度が上位25%）
        if np.isfinite(self.rich_thr):
            br = w.birth_regen[kids]
            row["births_rich"] = int((br >= self.rich_thr).sum())
            row["births_poor"] = int((br < self.rich_thr).sum())
            dead = np.flatnonzero(w.death_t[: w.n] == g) if g > 0 else np.array([], int)
            dr = w.death_regen[dead]
            row["deaths_rich"] = int((dr >= self.rich_thr).sum())
            row["deaths_poor"] = int((dr < self.rich_thr).sum())
        self.gen_rows.append(row)

    # ------------------------------------------------------------------ 表にまとめる
    def tables(self, w, stats: pd.DataFrame) -> dict:
        tl = pd.DataFrame({k: np.concatenate([c[k] for c in self.chunks]) for k in self.chunks[0]}) if self.chunks else pd.DataFrame()
        gen = stats.merge(pd.DataFrame(self.gen_rows), on="step", how="left")
        gen = gen.rename(columns={"pop": "population", "mean_motility": "motility_mean", "mean_chemotaxis": "chemotaxis_mean"})

        n = w.n
        ids = np.arange(n)
        code = (w.code[:n] & GENE_MASK).astype(np.int64)
        death = w.death_t[:n]
        ind = pd.DataFrame({
            "id": ids.astype(np.int32), "root": w.root[:n].astype(np.int32),
            "parent_a": w.parent[:n, 0].astype(np.int32), "parent_b": w.parent[:n, 1].astype(np.int32),
            "is_founder": w.parent[:n, 0] < 0,
            "birth_step": w.birth_t[:n].astype(np.int32),
            "death_step": pd.array(np.where(death >= 0, death, 0), dtype="Int32"),
            "fate": pd.Categorical([FATES[int(f)] for f in w.fate[:n]], categories=list(FATES.values())),
            "initial_age": w.init_age[:n].astype(np.int16),
            "genotype": code, "rule": [rule_name(int(c)) for c in code],
            "chemotaxis": w.chemo[:n].astype(np.float32), "motility": w.motility[:n].astype(np.float32),
            "n_children": w.n_children[:n].astype(np.int32),
            "birth_regen": w.birth_regen[:n].astype(np.float32), "death_regen": w.death_regen[:n].astype(np.float32),
        })
        ind.loc[death < 0, "death_step"] = pd.NA
        if len(tl):
            agg = tl.groupby("id").agg(steps_alive=("step", "size"), max_size=("size", "max"), mean_size=("size", "mean"),
                                       mean_energy=("energy", "mean"), total_intake=("intake", "sum"),
                                       n_moves=("moved", "sum"), n_matings=("mated", "sum"), mean_local_regen=("local_regen", "mean"))
            ind = ind.merge(agg, left_on="id", right_index=True, how="left")
            ind["steps_alive"] = ind["steps_alive"].fillna(0).astype(np.int32)
            for c in ("n_moves", "n_matings"):
                ind[c] = ind[c].fillna(0).astype(np.int32)

        # 遺伝子型
        last = int(gen["step"].iloc[-1])
        gt = ind.groupby("genotype").agg(rule=("rule", "first"), n_individuals=("id", "size"),
                                          first_birth_step=("birth_step", "min"), mean_children=("n_children", "mean"),
                                          mean_chemotaxis=("chemotaxis", "mean"), mean_motility=("motility", "mean"),
                                          n_alive_final=("fate", lambda f: int((f == "alive").sum())))
        if len(tl):
            tg = tl[["step", "id"]].merge(ind[["id", "genotype"]], on="id")
            cnt = tg.groupby(["genotype", "step"]).size()
            gt["peak_population"] = cnt.groupby(level=0).max()
            gt["peak_step"] = cnt.groupby(level=0).idxmax().map(lambda t: t[1])
            gt["last_alive_step"] = cnt.reset_index().groupby("genotype")["step"].max()
            gt["individual_steps"] = cnt.groupby(level=0).sum()
        bits = (gt.index.to_numpy()[:, None] >> np.arange(18)) & 1
        for k, nm in enumerate(BIT_NAMES):
            if nm != "B0":
                gt[f"has_{nm}"] = bits[:, k].astype(bool)
        gt = gt.reset_index().sort_values("n_individuals", ascending=False)

        L = self.L
        yy, xx = np.mgrid[0:L, 0:L]
        rmap = pd.DataFrame({"x": xx.ravel().astype(np.int16), "y": yy.ravel().astype(np.int16),
                             "regen_rel": self.regen0.ravel().astype(np.float32),
                             "rich": self.regen0.ravel() >= self.rich_thr})
        return {"generations": gen, "individuals": ind, "timeline": tl, "genotypes": gt, "regen_map": rmap}


# ====================================================================== 説明
PARAM_DOCS = {
    "size": "世界の一辺のマス数（上下・左右がつながったトーラス）",
    "n0": "初期個体数", "seed_cells": "初期個体の細胞数", "donate": "生殖で親1体が差し出す細胞数",
    "mature_size": "生殖できる最小の体の大きさ（細胞数）", "max_size": "体の大きさの上限（細胞数）",
    "p_dev": "1世代に各細胞が発生ルールで更新される確率",
    "p_move": "移動確率（動きやすさを進化させない場合）", "p_mate": "接触した成熟個体どうしが生殖する確率",
    "extra_refractory": "外から与える不応期（0＝なし）", "lifespan": "寿命（世代）", "accident": "1世代あたりの事故死の確率",
    "food": "表面の細胞1つが1世代に食べたい量", "maint": "細胞1つあたりの1世代の維持コスト",
    "grow_cost": "新しい細胞1つを作るコスト", "e_cap": "細胞1つあたりに貯められるエネルギー",
    "e_init": "初期個体のエネルギー", "e_child": "生まれた子のエネルギー",
    "f_max": "1マスにたまる栄養の上限", "regen": "空きマスの栄養が1世代に回復する量（場所の平均）",
    "evolve_motility": "動きやすさを遺伝・進化させるか", "motility_sd": "動きやすさの突然変異の標準偏差",
    "move_cost": "1マス動くときの細胞1つあたりのコスト",
    "chemotaxis": "走化性（進化させない場合の値）", "evolve_chemotaxis": "走化性を遺伝・進化させるか",
    "chemo_sd": "走化性の突然変異の標準偏差", "sense_cost": "探るコスト（走化性1・細胞1つ・1世代あたり）",
    "patchiness": "栄養の回復速度のムラの強さ（0＝一様）", "patch_scale": "ムラの大きさ（マス）",
    "drift_every": "この世代ごとにムラの模様が右（x+1）へ1マスずれる（0＝動かない）",
    "mutation": "遺伝子（B/Sルールの1ビット）ごとの突然変異率", "steps": "計算した世代数（上限）",
    "seed": "乱数シード（同じ設定・シードなら同じ結果）", "gif_every": "（未使用）",
}

COL_DOCS = {
    "generations": {
        "_": "1行＝1世代。世代 0 は開始時。population=0 の世代では集計値が空になる",
        "step": "世代", "population": "生きている個体数", "births": "その世代に生まれた子の数",
        "d_life": "寿命で死んだ数", "d_acc": "事故で死んだ数", "d_starve": "餓死した数（エネルギーがマイナス）",
        "d_collapse": "体の崩壊で死んだ数（細胞が0になった）",
        "mean_size": "体の大きさ（細胞数）の平均", "max_size": "体の大きさの最大", "size_sd": "体の大きさの標準偏差",
        "occupancy": "盤面のうち細胞がいるマスの割合", "mean_energy": "エネルギーの平均", "energy_sd": "エネルギーの標準偏差",
        "surface_ratio": "体のうち空きマスに接している細胞の割合（個体平均）",
        "mature_frac": "成熟サイズ以上の個体の割合",
        "B1": "遺伝子 B1 を持つ個体の割合（B1〜B8, S0〜S8 も同様。B0 は使われない遺伝子）",
        "roots": "子孫が残っている初期個体（系統）の数",
        "motility_mean": "動きやすさ（1世代に動く確率）の平均", "intake_per_cell": "細胞1つあたりの摂食量（食べたい量は food）",
        "moves": "その世代に動いた個体数", "food_level": "空きマスの栄養の平均（満タン＝1）",
        "chemotaxis_mean": "走化性（動くとき栄養の多い方を選ぶ確率）の平均", "chemo_moves": "走化性で方向を選んで動いた個体数",
        "rich_share": "細胞のうち豊かな場所（回復速度が上位25%）にいる割合。ランダムなら 0.25。ムラなしなら空",
        "genotypes": "遺伝子型の数", "eff_genotypes": "実質的な遺伝子型の数（exp(シャノン多様度)）",
        "top_share": "最多の遺伝子型の割合", "hetero": "遺伝的多様性（B1〜S8 の 2p(1−p) の平均。0〜0.5）",
        "chemotaxis_sd": "走化性の標準偏差（_q25, _median, _q75 は四分位）",
        "motility_sd": "動きやすさの標準偏差（_q25, _median, _q75 は四分位）",
        "selection_chemotaxis": "選択差：その世代に生殖した親の走化性の平均 − 世代の始めにいた全個体の平均。正なら走化性の高い個体が子を残した",
        "selection_motility": "選択差（動きやすさ）。定義は同上", "n_parents": "その世代に生殖した個体数",
        "births_rich": "豊かな場所（上位25%）で生まれた子の数", "births_poor": "それ以外の場所で生まれた子の数",
        "deaths_rich": "豊かな場所で死んだ数（崩壊死は含まない）", "deaths_poor": "それ以外の場所で死んだ数（崩壊死は含まない）",
    },
    "individuals": {
        "_": "1行＝1個体（途中で死んだ個体も含む全員）",
        "id": "個体番号（timeline.id と対応）", "root": "どの初期個体の系統か（初期個体の id。子は両親のどちらかの root をランダムに継ぐ）",
        "parent_a": "親の id（初期個体は -1）", "parent_b": "もう一方の親の id（初期個体は -1）", "is_founder": "初期個体か",
        "birth_step": "生まれた世代（初期個体は 0）。この世代から timeline に現れる",
        "death_step": "死んだ世代（この世代から timeline に現れない）。最後まで生きていれば空",
        "fate": "結末：alive（最後まで生存）/ lifespan（寿命）/ accident（事故）/ starvation（餓死）/ collapse（体の崩壊）",
        "initial_age": "開始時の年齢（初期個体はランダム、子は 0）",
        "genotype": "遺伝子（B/S ルールの18ビット整数。ビット k＝B[k]、ビット 9+k＝S[k]。B0 は 0 にそろえてある）",
        "rule": "遺伝子を B/S 表記にしたもの（例 B1/S1234）", "chemotaxis": "走化性（0〜1、一生変わらない）",
        "motility": "動きやすさ（0〜1、一生変わらない）", "n_children": "残した子の数",
        "birth_regen": "生まれた場所の回復速度（体の細胞の平均、全体の平均＝1）",
        "death_regen": "死んだ場所の回復速度（同上。崩壊死・生存中は空）",
        "steps_alive": "timeline に現れた世代数", "max_size": "一生のうち最大の体の大きさ", "mean_size": "体の大きさの平均",
        "mean_energy": "エネルギーの平均", "total_intake": "一生で食べた量の合計", "n_moves": "動いた回数",
        "n_matings": "生殖した回数", "mean_local_regen": "いた場所の回復速度の平均（全体の平均＝1）",
    },
    "timeline": {
        "_": "1行＝1世代×1個体（その世代の処理が終わった時点で生きている全個体）。性質（遺伝子・走化性など）は individuals と id で結合する",
        "step": "世代", "id": "個体番号", "size": "体の大きさ（細胞数）", "surface": "空きマスに接している細胞の数",
        "energy": "エネルギー", "intake": "その世代に食べた量", "age": "年齢（世代）",
        "x": "体の中心の x 座標（0〜size、トーラスを考えた円平均）", "y": "体の中心の y 座標（同上）",
        "local_regen": "いる場所の回復速度（体の細胞の平均、全体の平均＝1）",
        "moved": "その世代に動いたか", "mated": "その世代に生殖したか（親として）", "newborn": "その世代に生まれたか",
    },
    "genotypes": {
        "_": "1行＝1遺伝子型（B0 だけがちがうものは同じとみなす）。個体数の多い順",
        "genotype": "遺伝子（individuals.genotype と同じ）", "rule": "B/S 表記", "n_individuals": "この遺伝子型で生まれた個体の数",
        "first_birth_step": "最初に現れた世代", "mean_children": "子の数の平均", "mean_chemotaxis": "走化性の平均",
        "mean_motility": "動きやすさの平均", "n_alive_final": "最後の世代に生きていた数",
        "peak_population": "同時に生きていた数の最大", "peak_step": "その最大になった世代",
        "last_alive_step": "最後に生きていた世代", "individual_steps": "生きていた「個体×世代」の合計",
        "has_B1": "遺伝子 B1 を持つか（has_B1〜has_S8 も同様）",
    },
    "regen_map": {
        "_": "1行＝1マス。最初の世代の栄養の回復速度の地図（drift_every>0 なら、その世代ごとに模様が x+1 方向へずれる）",
        "x": "x 座標", "y": "y 座標", "regen_rel": "回復速度（全体の平均＝1。実際の値は regen × これ）",
        "rich": "豊かな場所（上位25%）か",
    },
}

FILE_DOCS = {
    "generations": "世代ごとの集計（個体数・死因・遺伝子の保有率・性質の平均とばらつき・選択差・場所別の誕生/死亡）",
    "individuals": "全個体の台帳（親・生死・死因・遺伝子・走化性・動きやすさ・子の数・一生の集計）",
    "timeline": "全世代×全個体の状態（大きさ・エネルギー・摂食・位置・いる場所の豊かさ・移動・生殖）",
    "genotypes": "遺伝子型ごとの集計（個体数・子の数・いつ栄えたか・遺伝子の有無）",
    "regen_map": "栄養の回復速度の地図（場所のムラ）",
}

MODEL_TEXT = """\
## シミュレーションのしくみ
- 盤面は {size}×{size} マス（上下・左右がつながっている）。1マス＝1細胞、8近傍でつながった同じ個体の細胞の集まり＝1個体
- **遺伝子**＝B/S ルール。各個体の体は、自分の細胞だけを数えた自分のルールで育つ・縮む
  - 自分の細胞：まわりの自分の細胞数 n について S[n]=0 なら（確率 p_dev で）死ぬ
  - 体に接する空きマス：そこから見た自分の細胞数 n について B[n]=1 なら（確率 p_dev で）自分の細胞になる（エネルギーが足りる分だけ）
  - ちぎれた断片は死ぬ（いちばん大きいかたまりだけ残る）
- **1世代の流れ**：発生 → 移動 → 摂食と代謝 → 生殖 → 死亡・加齢 → 栄養の回復
- **移動**：確率「動きやすさ」で体ごと1マス動く。方向は、確率「走化性」で栄養の多い方（体を2マス先へずらした位置の空きマスの栄養の合計が最大の方向）、それ以外はランダム
- **摂食**：表面の細胞は接している空きマスから合計 food まで食べる。栄養は食べると減り、空きマスで少しずつ回復する（回復速度は場所ごとにちがう＝ムラ）
- **エネルギー**：摂食で増え、維持（細胞×maint）・成長（新しい細胞×grow_cost）・移動（細胞×move_cost）で減る。マイナスで餓死
- **生殖**：接触した2個体がどちらも成熟サイズ以上なら確率 p_mate で、接触部分から donate 細胞ずつ出し合って子を作る。親は死なない
  - 子の遺伝子は両親の一様交叉＋突然変異。走化性・動きやすさは両親の平均＋正規分布の変異
- **死因**：寿命・事故・餓死・体の崩壊
"""


def make_readme(tables, params, meta) -> str:
    p = asdict(params)
    lines = [f"# アメーバの進化と繁殖 — シミュレーション結果データ", "",
             f"- 作成日時: {meta['created']}", f"- 計算した世代数: {meta['last_step']}（{'全滅' if meta['extinct'] else '最後まで生存'}）",
             f"- 計算時間: {meta['elapsed']:.1f} 秒", "",
             "このフォルダは、生成AIやプログラムで分析するためのデータです。表は Parquet 形式（pandas なら `pd.read_parquet('timeline.parquet')`）。",
             "各列の説明は下の表のほか、Parquet ファイルのメタデータ（列ごとの description）にも入っています。",
             f"ChatGPT・Claude・Gemini での分析のしかたとプロンプト例は `{GUIDE_NAME}` を見てください。", "",
             MODEL_TEXT.format(size=params.size), "## ファイル", "| ファイル | 行数 | 内容 |", "|---|---|---|"]
    for k, df in tables.items():
        lines.append(f"| `{k}.parquet` | {len(df):,} | {FILE_DOCS[k]} |")
    lines += [f"| `{GUIDE_NAME}` | – | 生成AI（ChatGPT・Claude・Gemini）での分析環境の作り方とプロンプト例 |",
              "| `generations.csv` | 同上 | generations.parquet と同じ内容（目で見る用） |",
              "| `settings.json` | – | 設定値（下の表と同じ） |", "",
              "## 設定", "| 項目 | 値 | 意味 |", "|---|---|---|"]
    for k, v in p.items():
        if k != "gif_every":
            lines.append(f"| `{k}` | {v} | {PARAM_DOCS.get(k, '')} |")
    lines += ["", "## 世代（step）の数え方",
              "- 世代 g の行＝g 回目の処理が終わった時点の状態（世代 0＝開始時）",
              "- individuals.birth_step＝timeline に初めて現れる世代、death_step＝timeline に現れなくなる最初の世代",
              "- 生まれたその世代のうちに死んだ個体は、timeline には現れない（steps_alive=0）",
              "- 生殖した直後に（同じ世代のうちに）死んだ親は timeline に現れないので、timeline.mated の合計は generations.n_parents の合計より少し少ない",
              "- 走化性・動きやすさ・遺伝子は一生変わらないので timeline には入れていない（individuals と id で結合する）", ""]
    for k, df in tables.items():
        doc = COL_DOCS[k]
        lines += [f"## 列の説明：{k}", doc["_"], "", "| 列 | 型 | 意味 |", "|---|---|---|"]
        for c in df.columns:
            lines.append(f"| `{c}` | {df[c].dtype} | {_col_doc(k, c)} |")
        lines.append("")
    lines += ["## 分析の例（Python）", "```python",
              "import pandas as pd",
              "ind = pd.read_parquet('individuals.parquet')",
              "tl = pd.read_parquet('timeline.parquet')",
              "# 走化性と子の数の関係（生きている途中の個体を除く）",
              "done = ind[ind.fate != 'alive']",
              "print(done[['chemotaxis', 'motility', 'n_children']].corr())",
              "# 個体の性質を時系列に結合",
              "tl = tl.merge(ind[['id', 'chemotaxis', 'motility', 'genotype', 'root']], on='id')",
              "```", "",
              "## このデータで調べられる問いの例",
              "- 子を多く残した個体の性質（走化性・動きやすさ・遺伝子・生まれた場所）は？",
              "- 走化性・動きやすさに選択はかかっているか（generations の選択差、individuals の n_children との関係）",
              "- 豊かな場所に個体が集まるのは、移動のためか、生まれ・死に方のちがいのためか（births_rich / deaths_rich、timeline の local_regen）",
              "- どの系統（root）・遺伝子型が、いつ、なぜ栄えたか（親子関係から系統樹も作れる）",
              "- 餓死する個体はどんな状態だったか（死ぬ直前の timeline）", ""]
    return "\n".join(lines)


def _col_doc(table, col):
    doc = COL_DOCS[table]
    if col in doc:
        return doc[col]
    if table == "generations" and col == "B0":
        return "遺伝子 B0 を持つ個体の割合（B0 は体の発生に使われない遺伝子なので、進化に影響しない）"
    if table == "generations" and col in BIT_NAMES:
        return f"遺伝子 {col} を持つ個体の割合"
    if table == "generations":
        for base, ja in (("chemotaxis", "走化性"), ("motility", "動きやすさ")):
            if col in (f"{base}_q25", f"{base}_median", f"{base}_q75"):
                return f"{ja}の四分位（{col.split('_')[-1]}：q25＝下から25%、median＝中央値、q75＝下から75%）"
    if table == "genotypes" and col.startswith("has_"):
        return f"遺伝子 {col[4:]} を持つか"
    return ""


def _parquet_bytes(df, table, params, meta):
    t = pa.Table.from_pandas(df, preserve_index=False)
    fields = [f.with_metadata({"description": _col_doc(table, f.name)}) for f in t.schema]
    md = dict(t.schema.metadata or {})
    md.update({b"description": COL_DOCS[table]["_"].encode(), b"settings": json.dumps(asdict(params), ensure_ascii=False).encode(),
               b"created": meta["created"].encode()})
    t = t.cast(pa.schema(fields, metadata=md))
    buf = io.BytesIO()
    pq.write_table(t, buf, compression="zstd")
    return buf.getvalue()


def build_zip(tables, params, meta) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("README.md", make_readme(tables, params, meta), compress_type=zipfile.ZIP_DEFLATED)
        if AI_GUIDE.exists():
            z.writestr(GUIDE_NAME, AI_GUIDE.read_text(encoding="utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("settings.json", json.dumps(asdict(params), ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("generations.csv", tables["generations"].to_csv(index=False).encode("utf-8-sig"), compress_type=zipfile.ZIP_DEFLATED)
        for k, df in tables.items():
            z.writestr(f"{k}.parquet", _parquet_bytes(df, k, params, meta), compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()
