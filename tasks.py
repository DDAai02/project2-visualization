"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

# *******************************************
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


SPECIES = ("setosa", "versicolor", "virginica")
POINT_COLORS = ("#2563a6", "#bd591c", "#68438f")
REGION_COLORS = ("#dbeafe", "#fde7d1", "#eadff5")
MARKERS = ("o", "^", "s")
PROBABILITY_LEVELS = np.linspace(0, 1, 21)
PROBABILITY_SCALE = Normalize(vmin=0, vmax=1)
# *******************************************


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # *******************************************
    # 网格底色表示模型预测，点的颜色与形状表示观测到的真实类别。
    ax.contourf(xx, yy, region, levels=np.arange(4) - 0.5,
                cmap=ListedColormap(REGION_COLORS))
    for label, name in enumerate(SPECIES):
        points = X[y == label]
        ax.scatter(points[:, 0], points[:, 1], label=name,
                   c=POINT_COLORS[label], marker=MARKERS[label],
                   s=32, edgecolors="white", linewidths=0.55)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.legend(title="Observed species", loc="upper left")
    # *******************************************


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # *******************************************
    # 最后一轴按模型类别顺序存放概率，每个子图取其中一层。
    for index, (ax, name) in enumerate(zip(axes, class_names)):
        image = ax.contourf(xx, yy, probabilities[..., index],
                            levels=PROBABILITY_LEVELS, norm=PROBABILITY_SCALE,
                            cmap="cividis")
        ax.set(title=name, xlabel="Petal length (cm)",
               xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    axes[0].set_ylabel("Petal width (cm)")
    # 共用一个色标，让三个类别和两种模型的颜色可以直接比较。
    axes[0].figure.colorbar(image, ax=axes, ticks=np.linspace(0, 1, 6),
                            label="Predicted probability", shrink=0.88)
    # *******************************************


# *******************************************
def _feature_bounds(X):
    pad = 0.08 * np.ptp(X, axis=0)
    return X.min(axis=0) - pad, X.max(axis=0) + pad


def _draw_boundary(ax, model, lower, upper, alpha):
    # Logistic 分数为零时两个类别各占 0.5。沿系数最大的轴求解，
    # 避免拿很小的系数做除数；网格坐标仍用原始厘米。
    weights = model.coef_[0]
    solved_axis = int(np.argmax(np.abs(weights)))
    first_axis, second_axis = [axis for axis in range(3) if axis != solved_axis]
    first, second = np.meshgrid(
        np.linspace(lower[first_axis], upper[first_axis], 60),
        np.linspace(lower[second_axis], upper[second_axis], 60),
    )
    solved = -(weights[first_axis] * first + weights[second_axis] * second
               + model.intercept_[0]) / weights[solved_axis]
    inside = (solved >= lower[solved_axis]) & (solved <= upper[solved_axis])
    surface = [None, None, None]
    surface[first_axis], surface[second_axis] = first, second
    surface[solved_axis] = np.where(inside, solved, np.nan)
    ax.plot_surface(*surface, color="#ce7058", alpha=alpha, linewidth=0,
                    shade=False, rcount=60, ccount=60)
    return Patch(facecolor="#ce7058", alpha=0.55, label="P(virginica) = 0.50")


def _draw_probabilities(ax, model, lower, upper, alpha):
    # 每个网格位置是一组假设的花朵测量值，单独查询模型概率。
    vectors = [np.linspace(low, high, size)
               for low, high, size in zip(lower, upper, (11, 15, 11))]
    grid = np.meshgrid(*vectors, indexing="ij")
    probes = np.column_stack([component.ravel() for component in grid])
    virginica_column = np.flatnonzero(model.classes_ == 2).item()
    probability = model.predict_proba(probes)[:, virginica_column]
    points = ax.scatter(*probes.T, c=probability, cmap="cividis",
                        norm=PROBABILITY_SCALE, s=11, alpha=alpha,
                        linewidths=0, depthshade=False)
    colorbar = ax.figure.colorbar(points, ax=ax, shrink=0.66, pad=0.08,
                                  ticks=np.linspace(0, 1, 6),
                                  label="P(virginica)")
    colorbar.solids.set_alpha(1)


def _draw_observations(ax, X, y):
    handles = []
    for label in (1, 2):
        points = X[y == label]
        ax.scatter(*points.T, marker=MARKERS[label], s=31, facecolors="white",
                   edgecolors=POINT_COLORS[label], linewidths=1, depthshade=False)
        handles.append(Line2D([], [], marker=MARKERS[label], linestyle="none",
                              markerfacecolor="white",
                              markeredgecolor=POINT_COLORS[label],
                              label=f"Observed {SPECIES[label]}"))
    return handles


def _label_3d_axes(ax, lower, upper, handles):
    ax.set(xlabel="Sepal width (cm)", ylabel="Petal length (cm)",
           zlabel="Petal width (cm)", xlim=(lower[0], upper[0]),
           ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
    ax.view_init(elev=24, azim=-52)
    ax.legend(handles=handles, loc="upper left", fontsize=8)
# *******************************************


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # The supplied binary model is fitted in raw feature units.
    # *******************************************
    lower, upper = _feature_bounds(X)
    plane = _draw_boundary(ax, model, lower, upper, alpha=0.34)
    observations = _draw_observations(ax, X, y)
    _label_3d_axes(ax, lower, upper, [*observations, plane])
    # *******************************************


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # *******************************************
    lower, upper = _feature_bounds(X)
    _draw_probabilities(ax, model, lower, upper, alpha=0.47)
    observations = _draw_observations(ax, X, y)
    _label_3d_axes(ax, lower, upper, observations)
    # *******************************************


# *******************************************
# Task #4, slides 54–57 — boundary and probabilities in the same view
def plot_boundary_probability_3d(ax, model, X, y):
    lower, upper = _feature_bounds(X)
    _draw_probabilities(ax, model, lower, upper, alpha=0.22)
    plane = _draw_boundary(ax, model, lower, upper, alpha=0.26)
    observations = _draw_observations(ax, X, y)

    # 固定萼片宽和花瓣长，沿花瓣宽方向穿过平面。
    # 三个示例点依次落在分界的下方、分界上和分界的上方。
    w2, w3, w4 = model.coef_[0]
    boundary_width = -(w2 * 3.0 + w3 * 5.0 + model.intercept_[0]) / w4
    example = np.array([[3.0, 5.0, 1.20], [3.0, 5.0, boundary_width],
                        [3.0, 5.0, 1.90]])
    line, = ax.plot(*example.T, color="#241d28", linewidth=2,
                    marker="D", markersize=5, markerfacecolor="#fdf4bd",
                    label="Example: vary petal width")
    _label_3d_axes(ax, lower, upper, [*observations, plane, line])
# *******************************************


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
