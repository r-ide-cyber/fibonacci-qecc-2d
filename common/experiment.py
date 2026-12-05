"""Notebook の計算規模の検査、進捗、結果と図の保存。"""

import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from scipy.stats import norm


MAX_WORK_BYTES = 256 * 1024**2
EVALUATOR_RESERVE_BYTES = 160 * 1024**2
SOFT_WORK = 12_000_000


def _atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def wilson_interval(successes, trials, confidence=0.95):
    """二項率の Wilson 区間。固定形状の判定には使用しない。"""
    if not trials:
        return np.nan, np.nan
    z = norm.ppf((1 + confidence) / 2)
    p = successes / trials
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / denominator
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == trials else min(1.0, center + radius)
    return lower, upper


class Run:
    def __init__(self, folder, tag, settings, *, save_results, save_figures):
        self.results = Path(folder) / "results" / tag
        self.figures = Path(folder) / "figures" / tag
        self.settings = dict(settings)
        self.save_results = save_results
        self.save_figures = save_figures
        self.started = perf_counter()

    def preflight(self, axis_length, mask_budget, *, extra_bytes=0):
        # 格子、ビット軌道、射影・縮約の作業表と結果行の保守的な概算。
        memory = 192 * axis_length**2 + 1536 * mask_budget + extra_bytes + EVALUATOR_RESERVE_BYTES
        work = axis_length**2 * mask_budget
        print(f"計算規模の概算  {axis_length}×{axis_length}, 最大 {mask_budget:,} マスク, "
              f"作業メモリ約 {memory / 1024**2:.1f} MiB", flush=True)
        if memory > MAX_WORK_BYTES:
            raise MemoryError(f"概算がメモリ上限 {MAX_WORK_BYTES / 1024**2:.0f} MiB を超えます。"
                              "サイズ、試行回数または消失率の点数を小さくしてください。")
        if (work > SOFT_WORK or axis_length > 63) and not self.settings["allow_large_run"]:
            raise RuntimeError("大規模計算のため開始前に停止しました。設定セルで ALLOW_LARGE_RUN を確認してください。")
        self.settings.update(planned_masks=mask_budget, estimated_work_bytes=memory,
                             max_work_bytes=MAX_WORK_BYTES)
        self._write_conditions("running")

    def _write_conditions(self, status):
        if self.save_results:
            metadata = dict(self.settings, status=status, elapsed_seconds=perf_counter() - self.started)
            _atomic_text(self.results / "conditions.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    def table(self, name, rows):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if self.save_results:
            _atomic_text(self.results / f"{name}.csv", frame.to_csv(index=False))
        return frame

    def checkpoint(self, name, rows, detail):
        self.table(name, rows)
        self._write_conditions("running")
        print(f"{detail}  経過 {perf_counter() - self.started:.2f} s", flush=True)

    def figure(self, name, fig):
        if self.save_figures:
            self.figures.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.figures / f"{name}.png", dpi=160, bbox_inches="tight")
            fig.savefig(self.figures / f"{name}.pdf", bbox_inches="tight")
        png = BytesIO()
        fig.savefig(png, format="png", dpi=120, bbox_inches="tight")
        display(Image(data=png.getvalue()))
        plt.close(fig)

    def finish(self):
        self._write_conditions("completed")
        print(f"計算時間 {perf_counter() - self.started:.2f} s", flush=True)
