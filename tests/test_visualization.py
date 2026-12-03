"""시각화 스모크 테스트."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from uspatial import visualization as viz  # noqa: E402
from uspatial.data import load_example  # noqa: E402
from uspatial.diagnostics import local_moran  # noqa: E402
from uspatial.models import SpatialModel, compare_models  # noqa: E402
from uspatial.weights import build_weights  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def setup():
    gdf = load_example("columbus")
    w = build_weights(gdf, method="queen")
    ols = SpatialModel(gdf, "CRIME", ["INC", "HOVAL"], w=w).fit()
    gwr = SpatialModel(gdf, "CRIME", ["INC", "HOVAL"], method="GWR").fit()
    return gdf, w, ols, gwr


def test_choropleth(setup):
    gdf = setup[0]
    ax = viz.plot_choropleth(gdf, "CRIME", k=4)
    assert ax.get_legend() is not None and "CRIME" in ax.get_title()
    with pytest.raises(ValueError):
        viz.plot_choropleth(gdf, "NOPE")


def test_moran_scatter_slope_is_morans_i(setup):
    gdf, w = setup[0], setup[1]
    ax = viz.plot_moran_scatter(gdf["CRIME"].to_numpy(), w)
    assert "0.500" in ax.get_legend().get_texts()[0].get_text()
    with pytest.raises(ValueError):
        viz.plot_moran_scatter(np.ones(3), w)


def test_lisa_and_connectivity(setup):
    gdf, w = setup[0], setup[1]
    lisa = local_moran(gdf["CRIME"].to_numpy(), w)
    ax = viz.plot_lisa_cluster(gdf, lisa)
    assert any("HH" in t.get_text() for t in ax.get_legend().get_texts())
    ax = viz.plot_weights_connectivity(gdf, w)
    n_links = sum(w.cardinalities.values()) // 2
    assert f"{n_links}개" in ax.get_title()
    with pytest.raises(ValueError):
        viz.plot_lisa_cluster(gdf.head(5), lisa)
    with pytest.raises(ValueError):
        viz.plot_weights_connectivity(gdf.head(5), w)


def test_gwr_and_residual_maps(setup):
    gdf, _, ols, gwr = setup
    assert "INC" in viz.plot_gwr_coefficients(gdf, gwr, "INC").get_title()
    with pytest.raises(ValueError):
        viz.plot_gwr_coefficients(gdf, gwr, "NOPE")
    with pytest.raises(ValueError):
        viz.plot_gwr_coefficients(gdf, ols, "INC")
    viz.plot_residual_map(gdf, ols.residuals)
    with pytest.raises(ValueError):
        viz.plot_residual_map(gdf, ols.residuals[:5])


def test_model_comparison(setup):
    _, _, ols, gwr = setup
    fig = viz.plot_model_comparison(compare_models([ols, gwr]))
    assert len(fig.axes) == 3
    with pytest.raises(ValueError):
        viz.plot_model_comparison(compare_models([ols]).drop(columns="aic"))
