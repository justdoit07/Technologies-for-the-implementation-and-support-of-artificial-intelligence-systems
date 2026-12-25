"""Графики по исходным выборкам и сохранённому журналу обучения."""
import csv, json
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter


def read_sets(root):
    data = {}
    for split in ("train", "validation", "test"):
        lines = (root / "data" / (split + ".jsonl")).read_text(encoding="utf-8-sig").splitlines()
        data[split] = [json.loads(s) for s in lines]
    return data


def prepare(ax):
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=11, colors="#172733")


def corpus_chart(data):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained",
                             gridspec_kw={"width_ratios":[1.45, 1, 1]})
    names = [name for name, _ in Counter(r["author"] for r in data["train"]).most_common()]
    for idx, (ax, split, label, color) in enumerate(zip(axes, data, ["Обучение", "Валидация", "Тест"],
                                                   ["#266287", "#168170", "#ac531a"])):
        prepare(ax)
        counts = Counter(r["author"] for r in data[split])
        vals = [counts[name] for name in names]
        ax.barh(range(7), vals, color=color, height=.54)
        ax.invert_yaxis()
        ax.set_yticks(range(7), [n.split()[-1] for n in names] if not idx else [""]*7)
        ax.set_xlim(0, max(vals)*1.28)
        ax.set_xticks([])
        ax.set_title(f"{label}  ({sum(vals):,})".replace(",", " "), loc="left", fontsize=13, weight="bold")
        for j, v in enumerate(vals):
            ax.text(v + max(vals)*.026, j, str(v), va="center", color="#172733", fontsize=11)
    return fig


def curves(root):
    with (root / "results/epochs.csv").open(encoding="utf-8-sig") as src:
        rows = list(csv.DictReader(src))
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1,2,figsize=(11,4.2), layout="constrained")
    for ax, metric, name in zip(axes, ["loss", "ppl"], ["Средние потери на токен", "Перплексия (PPL)"]):
        prepare(ax)
        ax.grid(axis="y", color="#dce4e7")
        ax.set_xticks(epochs)
        ax.set_xlim(.8,5.9)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".",",")))
        ax.set_xlabel("Эпоха", fontsize=11)
        ax.set_title(name, loc="left", fontsize=14, weight="bold",pad=10)
        for key, label, col in [("train","Обучение","#266287"),("validation","Валидация","#ad5015")]:
            vals = [float(r[key+"_"+metric]) for r in rows]
            ax.plot(epochs, vals, marker="o", lw=2.3, label=label, color=col)
            ax.text(5.14, vals[-1], f"{vals[-1]:.2f}".replace(".",","), color=col,
                    va="center", weight="bold", fontsize=11)
        ax.legend(loc="center right", frameon=False, fontsize=11)
        ax.margins(y=.1)
    return fig


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    corpus_chart(read_sets(root)).savefig(root / "results/corpus.png", dpi=180)
    curves(root).savefig(root / "results/training.png", dpi=180)
