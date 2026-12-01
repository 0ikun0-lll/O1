#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在验证批上为 XGBoost 搜温度与决策边际，比较平滑系数，输出总分最高的组合。"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F
import pipeline as P
sys.path.insert(0, r"D:\O1\O1_爆品早知道_资料包")
import evaluate as EV

GAIN_VEC = np.array([F.GAIN[t] for t in F.TIERS], dtype=np.float64)
TIER_IDX = {t: i for i, t in enumerate(F.TIERS)}


def ndcg_part(test, train, truth_df, scores):
    truth = {r["item_id"]: r["tier"] for r in truth_df.to_dict("records")}
    group = {r["item_id"]: (r["shop_main_cate"] or "ALL") for r in test.to_dict("records")}
    warm = set(train["shop_id"].astype(str).str.strip())
    is_cold = {r["item_id"]: (str(r["shop_id"]).strip() not in warm)
               for r in test.to_dict("records")}
    sd = {iid: float(s) for iid, s in zip(test["item_id"].values, scores)}
    macro, _, _, _ = EV.eval_stratified(truth, sd, group, min_group=20, k=100)
    cold = EV.eval_cold(truth, sd, is_cold, k=100)
    return macro, (cold[3] if cold else 0.0), 0.8 * macro + 0.2 * (cold[3] if cold else 0.0)


def run(data_dir, smoothing):
    train, test, shop, sh, ct = F.load_tables(data_dir)
    train = F.attach_external(train, shop, sh, ct)
    test = F.attach_external(test, shop, sh, ct)
    fb = F.FeatureBuilder(smoothing=smoothing, n_folds=4)
    fb.fit(train)
    Xtr = fb.transform_train(train)[0]
    Xte = fb.transform_test(test)
    drop = [c for c in Xtr.columns if c.endswith("_cat")]
    Xtr = Xtr.drop(columns=drop)
    Xte = Xte.drop(columns=drop)
    y = train["tier"].astype(str).str.strip().map(TIER_IDX).astype(int).values
    m = xgb.XGBClassifier(**P.DEFAULT_XGB_PARAMS)
    m.fit(Xtr, y)
    margin = m.predict(Xte, output_margin=True)

    truth = pd.read_csv(data_dir.rstrip("\\/") + "_truth.csv", encoding="utf-8-sig")
    tiers = test["item_id"].map(truth.set_index("item_id")["tier"]).values
    tc = np.array([TIER_IDX.get(t, 2) for t in tiers], dtype=np.int64)
    is_ft = (test["fulfillment_mode"].astype(str).str.strip() == "全托管").values

    rank = P.expected_gain(P.softmax(margin, 1.0))
    npart = ndcg_part(test, train, truth, rank)[2]

    cost_allow = np.array([0, 0, 2, 3, 4], dtype=np.float64)
    cost_reject = np.array([12, 8, 2, 0, 0], dtype=np.float64)
    floor_dec = np.where(is_ft, 0, 1)
    L_floor = float(np.mean(np.where(floor_dec == 1, cost_reject[tc], cost_allow[tc])))
    best = np.mean([min(cost_allow[i], cost_reject[i]) for i in tc])

    best_comb = None
    for T in [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        proba = P.softmax(margin, T)
        allow, reject = P.expected_costs(proba)
        delta = reject - allow
        for a in np.arange(0.0, 3.01, 0.25):
            for b in np.arange(0.0, 3.01, 0.25):
                dec = np.where(is_ft, 0, 1).astype(int)
                dec = np.where(is_ft & (delta < -a), 1, dec)
                dec = np.where((~is_ft) & (delta > b), 0, dec)
                L = float(np.mean(np.where(dec == 1, cost_reject[tc], cost_allow[tc])))
                if best_comb is None or L < best_comb[0]:
                    best_comb = (L, T, a, b)
    L, T, a, b = best_comb
    dec_score = max(0.0, (L_floor - L) / (L_floor - best)) if (L_floor - best) > 1e-9 else 0.0
    total = 0.6 * npart + 0.4 * dec_score
    return npart, dec_score, total, (T, a, b)


def main():
    data_dir = os.path.join(HERE, "data", "val")
    for sm in (20.0, 40.0):
        npart, dec, total, margins = run(data_dir, sm)
        print("smoothing=%-2.0f  NDCG部分=%.4f  决策=%.4f  总分=%.4f  边际(T,ft,ot)=%s"
              % (sm, npart, dec, total, margins))


if __name__ == "__main__":
    main()
