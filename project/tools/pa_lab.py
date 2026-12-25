#!/usr/bin/env python3
"""形 B の守り：どれかが効かなくなった時の1年と、やめる線（第161部、2026-12-25）。計画書 research/form_b_start.md。

使い方
  python3 -I -W ignore project/tools/pa_lab.py guard <op_lab.py export の npz> <sv の npz> <oy_lab.py run が書いた月の円の npz> <書き出し用の npz>
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
m = np.load(ARG[2])["r0"]                                                # 点数 M：円、1ティックの円（216か月）
np.savez_compressed(ARG[3], yen=np.tile(m[0], (20, 1)), tick=np.tile(m[1], (20, 1)))
sys.argv = ["x", CMD, ARG[0], ARG[1], ARG[3]]
import op_lab as G                                                       # noqa: E402

G.OUT = os.path.join(HERE, "..", "research", "form_b_start")
G.JA["n"] = "夜だけの日本株（点数 M）"
G.guard()
