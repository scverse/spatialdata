from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from anndata import AnnData
from anndata.tests.helpers import assert_equal

from spatialdata import SpatialData, concatenate
from spatialdata.models import TableModel
from tests.conftest import _get_shapes, _get_table

# notes on paths: https://github.com/orgs/scverse/projects/17/views/1?pane=issue&itemId=44066734
test_shapes = _get_shapes()


class TestMultiTable:
    def test_set_get_tables_from_spatialdata(self, full_sdata: SpatialData, tmp_path: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        adata0 = _get_table(region="polygon")
        adata1 = _get_table(region="multipolygon")
        full_sdata["adata0"] = adata0
        full_sdata["adata1"] = adata1

        adata2 = adata0.copy()
        del adata2.obs["region"]
        # fails because either none either all three 'region', 'region_key', 'instance_key' are required
        with pytest.raises(ValueError, match="Region key `region` not in `adata.obs`."):
            full_sdata["not_added_table"] = adata2

        adata3 = adata0.copy()
        del adata3.obs["instance_id"]
        with pytest.raises(ValueError, match="Instance key `instance_id` not in `adata.obs`."):
            full_sdata["not_added_table"] = adata3

        assert len(full_sdata.tables) == 3
        assert "adata0" in full_sdata.tables and "adata1" in full_sdata.tables
        full_sdata.write(tmpdir)

        full_sdata = SpatialData.read(tmpdir)
        assert_equal(adata0, full_sdata["adata0"])
        assert_equal(adata1, full_sdata["adata1"])
        assert "adata0" in full_sdata.tables and "adata1" in full_sdata.tables

    def test_null_values_in_instance_key_column(self, full_sdata: SpatialData):
        n_obs = full_sdata["table"].n_obs
        full_sdata["table"].obs["instance_id"] = range(n_obs)
        # introduce null values
        full_sdata["table"].obs.at[full_sdata["table"].obs_names[0], "instance_id"] = None
        with pytest.raises(ValueError, match="must not contain null values, but it does."):
            full_sdata.validate_table_in_spatialdata(table=full_sdata["table"])

    @pytest.mark.parametrize(
        "region_key, instance_key, error_msg",
        [
            (
                None,
                None,
                "Specified instance_key in table.uns 'instance_id' is not present as column in table.obs. "
                "Please specify instance_key.",
            ),
            (
                "region",
                None,
                "Specified instance_key in table.uns 'instance_id' is not present as column in table.obs. "
                "Please specify instance_key.",
            ),
            ("region", "instance_id", "Instance key column 'instance_id' not found in table.obs."),
            (None, "instance_id", "Instance key column 'instance_id' not found in table.obs."),
        ],
    )
    def test_change_annotation_target(self, full_sdata, region_key, instance_key, error_msg):
        n_obs = full_sdata["table"].n_obs
        ##
        with pytest.raises(
            ValueError, match=r"Mismatch\(es\) found between regions in region column in obs and target element: "
        ):
            # ValueError: Mismatch(es) found between regions in region column in obs and target element: labels2d, poly
            full_sdata.set_table_annotates_spatialelement("table", "poly")
        ##

        del full_sdata["table"].obs["region"]
        with pytest.raises(
            ValueError,
            match="Specified region_key in table.uns 'region' is not present as column in table.obs. "
            "Please specify region_key.",
        ):
            full_sdata.set_table_annotates_spatialelement("table", "poly")

        del full_sdata["table"].obs["instance_id"]
        full_sdata["table"].obs["region"] = pd.Categorical(["poly"] * n_obs)
        with pytest.raises(ValueError, match=error_msg):
            full_sdata.set_table_annotates_spatialelement(
                "table", "poly", region_key=region_key, instance_key=instance_key
            )

        full_sdata["table"].obs["instance_id"] = range(n_obs)
        full_sdata.set_table_annotates_spatialelement(
            "table", "poly", instance_key="instance_id", region_key=region_key
        )

        with pytest.raises(ValueError, match="'not_existing' column not present in table.obs"):
            full_sdata.set_table_annotates_spatialelement("table", "circles", region_key="not_existing")

    def test_set_table_nonexisting_target(self, full_sdata):
        with pytest.raises(
            ValueError,
            match="Annotation target 'non_existing' not present as SpatialElement in SpatialData object.",
        ):
            full_sdata.set_table_annotates_spatialelement("table", "non_existing")

    def test_set_table_annotates_spatialelement(self, full_sdata, tmp_path):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        del full_sdata["table"].uns[TableModel.ATTRS_KEY]
        with pytest.raises(
            TypeError, match="No current annotation metadata found. Please specify both region_key and instance_key."
        ):
            full_sdata.set_table_annotates_spatialelement("table", "labels2d", region_key="non_existent")
        with pytest.raises(ValueError, match="Instance key column 'non_existent' not found in table.obs."):
            full_sdata.set_table_annotates_spatialelement(
                "table", "labels2d", region_key="region", instance_key="non_existent"
            )
        with pytest.raises(ValueError, match="column not present"):
            full_sdata.set_table_annotates_spatialelement(
                "table", "labels2d", region_key="non_existing", instance_key="instance_id"
            )
        full_sdata.set_table_annotates_spatialelement(
            "table", "labels2d", region_key="region", instance_key="instance_id"
        )

        region = pd.Categorical(["circles"] * 50 + ["poly"] * 50)
        full_sdata["table"].obs["region"] = region

        full_sdata.set_table_annotates_spatialelement(
            "table", pd.Series(["circles", "poly"]), region_key="region", instance_key="instance_id"
        )

        full_sdata["table"].obs["region"] = pd.Categorical(["circles"] * full_sdata["table"].n_obs)
        full_sdata.set_table_annotates_spatialelement(
            "table", "circles", region_key="region", instance_key="instance_id"
        )
        full_sdata.write(tmpdir)

    @pytest.mark.parametrize("region", ["test_shapes", "non_existing"])
    def test_single_table(self, tmp_path: str, region: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        table = _get_table(region=region)

        # Create shapes dictionary
        shapes_dict = {
            "test_shapes": test_shapes["poly"],
        }

        if region == "non_existing":
            # annotation target not present in the SpatialData object
            with pytest.warns(UserWarning, match=r", which is not present in the SpatialData object"):
                SpatialData(
                    shapes=shapes_dict,
                    tables={"shape_annotate": table},
                )

        test_sdata = SpatialData(
            shapes=shapes_dict,
            tables={"shape_annotate": table},
        )

        test_sdata.write(tmpdir)
        sdata = SpatialData.read(tmpdir)
        assert isinstance(sdata["shape_annotate"], AnnData)
        assert_equal(test_sdata["shape_annotate"], sdata["shape_annotate"])

    def test_paired_elements_tables(self, tmp_path: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        table = _get_table(region="poly")
        table2 = _get_table(region="multipoly")
        table3 = _get_table(region="non_existing")
        # annotation target not present in the SpatialData object
        with pytest.warns(UserWarning, match=r", which is not present in the SpatialData object"):
            SpatialData(
                shapes={"poly": test_shapes["poly"], "multipoly": test_shapes["multipoly"]},
                tables={"poly_annotate": table, "multipoly_annotate": table3},
            )
        test_sdata = SpatialData(
            shapes={"poly": test_shapes["poly"], "multipoly": test_shapes["multipoly"]},
            tables={"poly_annotate": table, "multipoly_annotate": table2},
        )
        test_sdata.write(tmpdir)
        test_sdata = SpatialData.read(tmpdir)
        assert len(test_sdata.tables) == 2

    def test_single_table_multiple_elements(self, tmp_path: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        table = _get_table(region=["poly", "multipoly"])
        subset = table[table.obs.region == "multipoly"]
        with pytest.raises(ValueError, match="Regions in"):
            TableModel.validate(subset)

        test_sdata = SpatialData(
            shapes={
                "poly": test_shapes["poly"],
                "multipoly": test_shapes["multipoly"],
            },
            tables={"table": table},
        )
        test_sdata.write(tmpdir)
        SpatialData.read(tmpdir)

    def test_multiple_table_without_element(self, tmp_path: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        table = _get_table(region=None, region_key=None, instance_key=None)
        table_two = _get_table(region=None, region_key=None, instance_key=None)

        sdata = SpatialData(
            tables={"table": table, "table_two": table_two},
        )
        sdata.write(tmpdir)
        SpatialData.read(tmpdir)

    def test_multiple_tables_same_element(self, tmp_path: str):
        tmpdir = Path(tmp_path) / "tmp.zarr"
        table = _get_table(region="test_shapes")
        table2 = _get_table(region="test_shapes")

        test_sdata = SpatialData(
            shapes={
                "test_shapes": test_shapes["poly"],
            },
            tables={"table": table, "table2": table2},
        )
        test_sdata.write(tmpdir)
        SpatialData.read(tmpdir)


def test_concatenate_sdata_multitables():
    sdatas = [
        SpatialData(
            shapes={f"poly_{i + 1}": test_shapes["poly"], f"multipoly_{i + 1}": test_shapes["multipoly"]},
            tables={"table": _get_table(region=f"poly_{i + 1}"), "table2": _get_table(region=f"multipoly_{i + 1}")},
        )
        for i in range(3)
    ]

    with pytest.warns(
        UserWarning,
        match="Duplicate table names found.",
    ):
        concatenate(sdatas)

    merged_sdata = concatenate(sdatas, concatenate_tables=True)
    assert merged_sdata.tables["table"].n_obs == 300
    assert merged_sdata.tables["table2"].n_obs == 300
    assert all(merged_sdata.tables["table"].obs.region.unique() == ["poly_1", "poly_2", "poly_3"])
    assert all(merged_sdata.tables["table2"].obs.region.unique() == ["multipoly_1", "multipoly_2", "multipoly_3"])


@pytest.mark.parametrize("keys", [None, ["first", "second", "third"]])
def test_concatenate_partially_shared_tables(keys: list[str] | None) -> None:
    sdatas = [
        SpatialData(
            shapes={region: test_shapes["poly"]},
            tables={name: _get_table(region=region) for name in names},
        )
        for region, names in [("left", ("a", "b")), ("middle", ("a", "c")), ("right", ("a", "b"))]
    ]

    merged = concatenate(sdatas, concatenate_tables=True, label="source", keys=keys, index_unique="-")

    assert {name: table.obs.region.unique().tolist() for name, table in merged.tables.items()} == {
        "a": ["left", "middle", "right"],
        "b": ["left", "right"],
        "c": ["middle"],
    }
    sources = keys or ["0", "1", "2"]
    assert merged.tables["a"].obs["source"].unique().tolist() == sources
    assert merged.tables["b"].obs["source"].tolist() == [sources[0]] * 100 + [sources[2]] * 100
    assert merged.tables["b"].obs_names[100] == f"0-{sources[2]}"


@pytest.mark.parametrize("existing_first", [True, False])
def test_concatenate_preserves_existing_suffixes(existing_first: bool) -> None:
    first, second = (SpatialData(tables={"table": _get_table(region=None)}) for _ in range(2))
    existing = SpatialData(shapes={"TABLE_2": test_shapes["poly"]}, tables={"table_0": _get_table(region=None)})
    sdatas = [existing, first, second] if existing_first else [first, second, existing]

    with pytest.warns(UserWarning, match="Duplicate table names found"):
        merged = concatenate(sdatas)

    assert set(merged.tables) == {"table_0", "table_1", "table_3"}
    assert_equal(merged.tables["table_0"], existing.tables["table_0"])
    assert_equal(merged.tables["table_1"], first.tables["table"])
    assert_equal(merged.tables["table_3"], second.tables["table"])


def test_concatenate_tables_from_generator() -> None:
    sdatas = (SpatialData(tables={name: _get_table(region=None)}) for name in ("first", "second"))
    assert list(concatenate(sdatas).tables) == ["first", "second"]


def test_static_set_annotation_target():
    test_sdata = SpatialData(
        shapes={
            "test_shapes": test_shapes["poly"],
        }
    )
    table = _get_table(region="test_non_shapes")
    table_target = table.copy()
    table_target.obs["region"] = pd.Categorical(["test_shapes"] * table_target.n_obs)
    table_target = SpatialData.update_annotated_regions_metadata(table_target)
    assert table_target.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] == ["test_shapes"]

    test_sdata["another_table"] = table_target

    table.obs["diff_region"] = pd.Categorical(["test_shapes"] * table.n_obs)
    table = SpatialData.update_annotated_regions_metadata(table, region_key="diff_region")
    assert table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] == ["test_shapes"]

    test_sdata["yet_another_table"] = table
