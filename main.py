"""Fit the supplied Iris models and save the assignment figures."""
import argparse
# *******************************************
from functools import partial
# *******************************************
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (
    plot_boundary_3d,
    # *******************************************
    plot_boundary_probability_3d,
    # *******************************************
    plot_probabilities,
    plot_probability_3d,
    plot_regions,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    # *******************************************
    train_features = scaler.transform(X[train])
    validation_features = scaler.transform(X[val])
    grid_features = scaler.transform(grid)
    # *******************************************

    # *******************************************
    models = (
        ("logistic", "Logistic regression", LogisticRegression(max_iter=500)),
        ("forest", "Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    )
    jobs = []
    for name, title, model in models:
        model.fit(train_features, y[train])
        p = model.predict_proba(grid_features)
        region = model.classes_[p.argmax(axis=1)].reshape(xx.shape)
        class_names = iris.target_names[model.classes_]
        predictions = model.predict(validation_features)
        correct = np.count_nonzero(predictions == y[val])
        print(f"{name} validation accuracy {correct}/{len(val)} ({correct / len(val):.1%})")
        jobs.extend([
            (f"{name}_regions", f"{title}: decision regions", "2d",
             partial(plot_regions, xx=xx, yy=yy, region=region, X=X, y=y)),
            (f"{name}_probabilities", f"{title}: class probabilities", "panels",
             partial(plot_probabilities, xx=xx, yy=yy,
                     probabilities=p.reshape(*xx.shape, -1), class_names=class_names)),
        ])
    # *******************************************

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    jobs.extend([
        # *******************************************
        ("boundary_3d", "Logistic regression: 3D decision plane", "3d",
         partial(plot_boundary_3d, model=model3, X=X3, y=y3)),
        ("probability_3d", "Logistic regression: 3D probability probes", "3d",
         partial(plot_probability_3d, model=model3, X=X3, y=y3)),
        # *******************************************
        # *******************************************
        # Task 4：扩展复用相同的二分类模型，并随基础图一起保存。
        ("boundary_probability_3d", "Crossing the decision plane", "3d",
         partial(plot_boundary_probability_3d, model=model3, X=X3, y=y3)),
        # *******************************************
    ])

    todo = 0
    for name, title, kind, draw in jobs:
        if kind == "panels":
            # *******************************************
            fig, ax = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
            # *******************************************
        elif kind == "3d":
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(projection="3d")
            # *******************************************
            fig.subplots_adjust(left=0.04, right=0.98, bottom=0.08, top=0.90)
            # *******************************************
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        try:
            draw(ax)
            # *******************************************
            fig.suptitle(title)
            # *******************************************
            fig.savefig(args.out / f"{name}.png", dpi=160)
            print("SAVED", name)
        except NotImplementedError as exc:
            todo += 1
            print("TODO", exc)
        finally:
            plt.close(fig)

    print("Unfinished plotting calls:", todo)
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()
