import json
import pytest

from anton.core.tools.generate_artifact import observed_data


def test_complete_source_records_survive_without_model_transcription():
    original = {"columns": ["sku", "revenue"], "rows": [[f"SKU-{i}", i * 7.25] for i in range(70)]}
    data, notes = observed_data.collect(original)
    key = observed_data.identity(original)
    assert data[key] == original
    assert "window.ARTIFACT_DATA" in notes
    assert 'is an ARRAY with 70 elements' in notes
    assert f'window.ARTIFACT_DATA["{key}"]["rows"]' in notes


def test_host_binding_is_lossless_and_does_not_allow_data_to_close_a_script():
    value = {"records": [{"label": '</script><script>throw Error("injected")</script>', "amount": 73.25}]}
    data = {observed_data.identity(value): value}
    page = observed_data.bind("<!doctype html><html><head></head><body></body></html>", data)
    assert '</script><script>throw Error' not in page
    assert observed_data.previous_data(page) == data
    assert observed_data.previous_data(observed_data.bind(page, data)) == data
    assert page.count('id="cowork-observed-json"') == 1
    assert observed_data.strip_binding(page) == "<!doctype html><html><head></head><body></body></html>"


def test_binding_ignores_comment_tags_and_respects_quoted_tag_delimiters():
    value = {"rows": [1, 2, 3]}
    data = {observed_data.identity(value): value}
    source = '<html><!-- <head> \u2028 -->\n<head data-label="a > b"><title>Data</title></head><body></body></html>'
    result = observed_data.bind(source, data)
    assert '<!-- <head> \u2028 -->' in result
    assert '<head data-label="a > b"><meta charset="utf-8" data-cowork-observed><script' in result
    assert observed_data.previous_data(result) == data


@pytest.mark.parametrize("end_tag", ["</SCRIPT >", "</script\t\n bar>", "</script/>"])
def test_binding_is_read_and_stripped_at_every_end_tag_a_browser_accepts(end_tag):
    value = {"rows": [1, 2, 3]}
    data = {observed_data.identity(value): value}
    page = "<!doctype html><html><head></head><body></body></html>"
    edited = observed_data.bind(page, data).replace("</script>", end_tag)
    assert observed_data.previous_data(edited) == data
    assert observed_data.strip_binding(edited) == page


@pytest.mark.parametrize("key", ["access_token", "apiKey", "x-api-key", "private_key", "aws_secret_access_key", "dsn"])
def test_credential_keys_are_recognized_in_common_spellings(key):
    assert observed_data.credential_bearing({"source": {key: "value"}})
    assert not observed_data.credential_bearing({"source": {"rows": [1, 2]}})


@pytest.mark.parametrize("key", ["supply_api_key", "MY_API_TOKEN", "X-Auth-Token"])
def test_credentials_with_prefixes_are_rejected(key):
    assert observed_data.credential_bearing({"source": {key: "dummy-secret"}})


def test_credential_url_is_rejected_but_normal_urls_and_keys_are_allowed():
    assert observed_data.credential_bearing({"source": "postgres://user:pass@host/db"})
    assert not observed_data.credential_bearing({"source": "postgres://host/db", "primary_key": 42})


def test_handoff_passes_through_output_scrubber(monkeypatch):
    monkeypatch.setattr(observed_data, "scrub_output", lambda text: text.replace("dummy-secret", "[REDACTED]"))
    assert observed_data.credential_bearing({"rows": [{"note": "dummy-secret"}]})


def test_edit_keeps_existing_observed_data_when_no_new_query_is_needed():
    original = {"rows": [["A", 3.5], ["B", 8.25]]}
    data = {observed_data.identity(original): original}
    page = observed_data.bind("<html><body>Existing chart</body></html>", data)
    restored, notes = observed_data.collect(None, page)
    assert restored == data
    replaced, _ = observed_data.collect({"rows": [["C", 1.0]]}, page)
    assert list(replaced.values()) == [{"rows": [["C", 1.0]]}]
    assert "Existing chart" in observed_data.strip_binding(page)


def test_large_handoff_bypasses_the_console_cap_but_refuses_symlinks(tmp_path):
    folder = tmp_path / "artifact"
    folder.mkdir()
    value = {"rows": [[f"record-{i}", i * 9] for i in range(1500)]}
    handoff = folder / "observed-data.json"
    handoff.write_text(json.dumps(value))
    assert handoff.stat().st_size > 10000
    assert observed_data.read_handoff(folder) == value
    handoff.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text('{"private": "outside"}')
    handoff.symlink_to(outside)
    with pytest.raises(OSError):
        observed_data.read_handoff(folder)
def test_contract_keeps_small_objects_exact_and_describes_arrays():
    value = {"segments": {str(i): {"amount": i * 17.25, "open": "no"} for i in range(12)},
             "records": [{"key": str(i), "value": i * 3} for i in range(30)]}
    data, text = observed_data.collect(value)
    assert data == {observed_data.identity(value): value}
    assert '"open":"no"' in text
    assert "is an ARRAY with 30 elements; iterate this array directly" in text
    assert "is an OBJECT with these exact observed values" in text


@pytest.mark.parametrize("key", ["key", "primary_key", "sort_key", "token_count", "token_type", "auth_status",
                                 "auth_method", "password_changed_at", "input_tokens", "author"])
def test_ordinary_data_columns_are_not_credentials(key):
    assert not observed_data.credential_bearing({"records": [{key: 3}]})


@pytest.mark.parametrize("key", ["supply_api_key", "MY_API_TOKEN", "X-Auth-Token", "db_password", "clientSecret"])
def test_credential_names_are_recognized_in_common_spellings(key):
    assert observed_data.credential_bearing({"source": {key: "value"}})


def _sales_with_totals():
    rows = []
    for month in ["2030-01", "2030-02", "2030-03"]:
        for store in ["North", "South"]:
            parts = [{"month": month, "store": store, "category": name, "sales": sales, "returns": returns, "margin_pct": 31.5}
                     for name, sales, returns in [("Books", 120, 4), ("Games", 75, 2), ("Music", 40, 1)]]
            rows += parts + [{"month": month, "store": store, "category": "Total", "sales": 235, "returns": 7, "margin_pct": 30.0}]
    return rows


def test_rows_that_sum_their_group_are_marked_in_the_contract():
    rows = _sales_with_totals()
    assert observed_data.total_rows(rows) == [
        {"field": "category", "value": "Total", "by": ["month", "store"], "measures": ["sales", "returns"]}]
    _, text = observed_data.collect({"sales": rows})
    assert 'TOTAL ROWS: elements where "category" = "Total" hold the sum of the other elements with the same month, store for sales, returns.' in text


def test_ordinary_rows_and_a_lone_nonzero_part_are_not_totals():
    plain = [r for r in _sales_with_totals() if r["category"] != "Total"]
    assert observed_data.total_rows(plain) == []
    # Only one category has returns, so its row equals "the sum" of the others without being a total.
    lone = [dict(r, returns=4 if r["category"] in {"Books", "Total"} else 0) for r in _sales_with_totals()]
    assert [m["value"] for m in observed_data.total_rows(lone)] == ["Total"]
    _, text = observed_data.collect({"sales": plain})
    assert "TOTAL ROWS" not in text
    # The third line number equals 1 + 2 in every order, but quantities and amounts do not add up.
    lines = [{"order": order, "line": line, "item": item, "quantity": quantity, "amount": quantity * 4.5}
             for order in ["A-1", "A-2", "A-3"]
             for line, item, quantity in [(1, "bolt", 30), (2, "nut", 12), (3, "washer", 50)]]
    assert observed_data.total_rows(lines) == []


def test_a_sum_that_includes_total_rows_is_reported_with_its_parts():
    data = {"key": {"sales": _sales_with_totals()}}
    found = {item["value"]: item for item in observed_data.double_counts(data)}
    whole = found[2 * 6 * 235]
    assert whole["parts"] == 6 * 235 and whole["measure"] == "sales" and whole["scope"] == ""
    assert whole["path"] == 'window.ARTIFACT_DATA["key"]["sales"]'
    assert (whole["field"], whole["marker"]) == ("category", "Total")
    assert found[2 * 2 * 235]["scope"] == 'month = "2030-01"'
    # Correct sums, and sums too small to tell apart from other counts, are never reported.
    assert 6 * 235 not in found and all(abs(value) >= 10 for value in found)
    assert observed_data.double_counts({"key": {"sales": [r for r in _sales_with_totals() if r["category"] != "Total"]}}) == []


def test_figure_facts_are_embedded_only_when_asked_and_stripped_with_the_data():
    value = {"sales": _sales_with_totals()}
    data = {observed_data.identity(value): value}
    page = "<!doctype html><html><head></head><body></body></html>"
    assert 'id="cowork-figure-checks"' not in observed_data.bind(page, data)
    checked = observed_data.bind(page, data, checks=True)
    facts = json.loads(checked.split('id="cowork-figure-checks" type="application/json" data-cowork-observed>')[1].split("</script>")[0])
    assert 2 * 6 * 235 in [item["value"] for item in facts["doubleCounts"]]
    assert observed_data.previous_data(checked) == data
    assert observed_data.strip_binding(checked) == page


def test_contract_distinct_values_keeps_categorical_and_small_ints_but_omits_floats_and_large_int_series():
    rows = [
        {
            "region": ["North", "South", "East"][i % 3],
            "active": None if i == 0 else (i % 2 == 0),
            "month_nullable": None if i == 0 else ((i - 1) % 12) + 1,
            "thirteen_ints": (i % 13) + 1,
            "long_int_ids": 10**19 + (i % 12),
            "mixed_small": "N/A" if i == 0 else (i % 4) + 1,
            "dirty_numeric": "N/A" if i == 0 else 100 + i,
            "revenue": None if i == 0 else round(100.25 + i * 13.7, 2),
            "int_and_float": 1 if i == 0 else 1.5,
            "units": None if i == 0 else 1000 + i * 7,
        }
        for i in range(30)
    ]
    summary = observed_data.contract(rows)
    dv = summary["distinct_values"]
    assert dv["region"] == ["North", "South", "East"]
    assert dv["active"] == [None, False, True]
    assert dv["month_nullable"] == [None, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    assert dv["mixed_small"] == ["N/A", 2, 3, 4, 1]
    assert "thirteen_ints" not in dv
    assert "long_int_ids" not in dv
    assert "dirty_numeric" not in dv
    assert "revenue" not in dv
    assert "int_and_float" not in dv
    assert "units" not in dv


def test_runtime_contract_bounds_large_homogeneous_keyed_maps_without_losing_fields():
    by_site = {
        f"SITE-{i:03d}": {
            "name": f"Site {i}",
            "region": ["North", "South", "East"][i % 3],
            "orders": i * 10,
            **({"warning": "delayed"} if i == 150 else {}),
        }
        for i in range(200)
    }
    _, text = observed_data.collect({"by_site": by_site})
    assert "OBJECT map with 200 keys" in text
    assert '"SITE-000"' in text and '"SITE-015"' in text
    assert "184 more omitted" in text
    # Union of fields across ALL mapped objects preserves optional field from entry #150.
    assert '"warning"' in text
    assert '"SITE-199"' not in text
    assert len(text) < 2500

    # Homogeneous keyed dict of record arrays (e.g. 20 regions with identical row schema).
    by_region = {
        f"Region-{i:02d}": [{"month": "2026-01", "val": i * 5}, {"month": "2026-02", "val": i * 7}]
        for i in range(20)
    }
    _, rtext = observed_data.collect({"by_region": by_region})
    assert "OBJECT map with keys" in rtext
    assert "Each mapped array element has source fields" in rtext
    assert '"Region-19"' in rtext  # all 20 short keys fit under 800-char key list
    assert '["Region-00"] is an ARRAY' in rtext
    assert '["Region-19"] is an ARRAY' not in rtext


def test_runtime_contract_does_not_collapse_heterogeneous_named_tables():
    # 15 distinct tables with disjoint column schemas must ALL retain full descriptions.
    tables = {
        f"table_{i}": [{f"col_{i}_a": j, f"col_{i}_b": f"v{j}"} for j in range(10)]
        for i in range(15)
    }
    _, text = observed_data.collect(tables)
    assert "OBJECT map" not in text
    for i in range(15):
        assert f'["table_{i}"] is an ARRAY with 10 elements' in text
        assert f'"col_{i}_a"' in text


def test_runtime_contract_keeps_compact_small_arrays_and_caps_oversized_small_arrays():
    small_ok = [{"k": f"item-{i}", "v": i} for i in range(6)]
    _, ok_text = observed_data.collect({"summary": small_ok})
    assert '"item-5"' in ok_text  # compact <= 1600 chars: all 6 retained

    small_huge = [
        {
            "k": f"item-{i}",
            "status": ["open", "closed", "pending"][i % 3],
            "blob": f"blob-{i}-" + ("x" * 600),
            **({"late_optional": "flag"} if i == 5 else {}),
        }
        for i in range(6)
    ]
    _, huge_text = observed_data.collect({"heavy": small_huge})
    example_line = next(line for line in huge_text.splitlines() if "Example elements (descriptive only):" in line)
    assert '"item-0"' in example_line and '"item-1"' in example_line
    assert '"item-5"' not in example_line  # exceeded 1600 chars: fell back to first 2 sample elements
    assert "blob-5-" not in huge_text
    # Schema fields (including optional key on row 5) and categorical distinct_values survive!
    assert '"late_optional"' in huge_text
    assert "Observed low-cardinality field values:" in huge_text
    assert '"pending"' in huge_text


def test_runtime_contract_long_keys_13_to_16_never_emit_negative_or_zero_omitted():
    # 13 keys of ~80 chars each -> len(keys_json) > 800, previously produced (-3 more omitted)
    long_map = {
        f"long-facility-identifier-with-detailed-region-and-code-{i:02d}-" + ("x" * 20): {
            "count": i,
            "status": "ok",
            "extra": "a" * 500,
        }
        for i in range(13)
    }
    _, text = observed_data.collect({"by_long_key": long_map})
    assert "OBJECT map with 13 keys" in text
    assert "-" not in text.split("more omitted")[0].split("(")[-1]
    assert "0 more omitted" not in text
    assert "more omitted)" in text


def test_runtime_contract_bounds_nested_keyed_maps_without_all_fields_explosion():
    # 24 months x 500 SKUs = 12,000 inner keys; must stay tightly bounded
    nested = {
        f"2026-{(m % 12) + 1:02d}-{m:02d}": {
            f"SKU-{m:02d}-{s:04d}": {"qty": s, "cost": round(s * 1.5, 2)}
            for s in range(500)
        }
        for m in range(24)
    }
    _, text = observed_data.collect({"by_month_sku": nested})
    lines = text.splitlines()
    outer_idx = next(
        i for i, line in enumerate(lines) if '["by_month_sku"] is an OBJECT map with keys' in line
    )
    assert "Each mapped object has source fields" not in lines[outer_idx + 1]  # outer map values are nested maps, not flat records
    assert 'Each mapped object has source fields ["qty","cost"].' in text  # sampled inner SKU map keeps its record schema
    assert "SKU-00-0499" not in text and "SKU-15-0000" not in text
    assert len(text) < 4000


def test_runtime_contract_preserves_heterogeneous_tables_sharing_common_key_and_mixed_top_level():
    # 15 distinct tables where table 0 is wide (20 cols incl. 'date') and tables 1-14 each have 'date' + unique metric
    tables = {
        "overview": [{"date": "2026-01-01", **{f"ov_{k}": k for k in range(19)}} for _ in range(5)],
        **{
            f"metric_table_{i}": [{"date": "2026-01-01", f"metric_{i}": i * 10} for _ in range(5)]
            for i in range(1, 15)
        },
    }
    _, text = observed_data.collect(tables)
    assert "OBJECT map" not in text
    for i in range(1, 15):
        assert f'["metric_table_{i}"] is an ARRAY' in text
        assert f'"metric_{i}"' in text

    # Mixed top-level object with 50 scalar KPIs + 1 array 'orders' must NOT hide 'orders'
    mixed_top = {f"kpi_{i}": i * 1.5 for i in range(50)}
    mixed_top["orders"] = [{"id": f"O-{i}", "amt": i * 10} for i in range(10)]
    _, mixed_text = observed_data.collect(mixed_top)
    assert "OBJECT map" not in mixed_text
    assert '["orders"] is an ARRAY with 10 elements' in mixed_text

    # 13 mixed-type scalar KPIs under compact=False must NOT collapse
    mixed_kpis = {
        **{f"count_{i}": i for i in range(6)},
        **{f"label_{i}": f"v{i}" for i in range(6)},
        "is_final": True,
    }
    lines = observed_data.runtime_contract(mixed_kpis, "window.ARTIFACT_DATA", compact=False)
    joined = "\n".join(lines)
    assert "OBJECT map" not in joined
    assert '["is_final"] = true' in joined


def test_runtime_contract_samples_non_empty_entries_and_surfaces_total_rows_from_later_mapped_arrays():
    # Leading entries are empty [] / None; later entry holds real rows including TOTAL ROWS
    by_region = {
        "Region-00": [],
        "Region-01": None,
        **{
            f"Region-{i:02d}": [{"month": "2030-01", "store": "North", "category": "Books", "sales": 100, "returns": 2, "margin_pct": 30.0}]
            for i in range(2, 18)
        },
        "Region-18": _sales_with_totals(),
    }
    _, text = observed_data.collect({"by_region": by_region})
    assert "OBJECT map with" in text
    # Must sample non-empty entries rather than empty Region-00 / None Region-01
    assert '["Region-02"] is an ARRAY' in text
    assert '["Region-00"] is an ARRAY' not in text
    # Must surface TOTAL ROWS warning from non-sampled Region-18 to match double_counts()
    assert 'TOTAL ROWS: elements where "category" = "Total"' in text
    assert "Some entries are null." in text


def test_runtime_contract_preserves_multi_section_root_and_distinct_lookup_tables():
    # 15-key dashboard root: meta + kpis + 13 distinct large (>6KB) lookup maps (different schemas)
    root = {
        "meta": {"source": "erp", "currency": "USD"},
        "kpis": {"total_orders": 1200, "on_time_pct": 94.2},
        **{
            f"by_entity_{i}": {
                f"E{i}-{j:03d}": {f"field_{i}_a": j, f"field_{i}_b": f"val-{j}-" + ("x" * 60)}
                for j in range(100)
            }
            for i in range(13)
        },
    }
    _, text = observed_data.collect(root)
    assert 'window.ARTIFACT_DATA[' in text
    # Outer root must NOT collapse to OBJECT map; every section stays visible while inner maps collapse
    assert '["meta"]' in text and '["kpis"]' in text
    for i in range(13):
        assert f'["by_entity_{i}"] is an OBJECT map with 100 keys' in text
        assert f'"field_{i}_a"' in text

    # 13 distinct large (>6KB) numeric lookup maps with disjoint key spaces must NOT collapse outer dict
    distinct_numeric = {
        f"metric_map_{i}": {f"NAMESPACE_{i}_ITEM_IDENTIFIER_{j:04d}": j * 1.5 for j in range(250)}
        for i in range(13)
    }
    _, num_text = observed_data.collect(distinct_numeric)
    for i in range(13):
        assert f'["metric_map_{i}"] is an OBJECT map with 250 keys' in num_text


def test_runtime_contract_rejects_disjoint_sibling_metadata_totals_and_tables():
    # 40 homogeneous large (>6KB total) site dicts + 1 disjoint 'metadata' + 1 disjoint 'totals'
    mixed_sites = {
        **{
            f"SITE-{i:03d}": {
                "rev": i * 100,
                "cost": i * 60,
                "margin": 0.4,
                "units": i * 5,
                "desc": f"Regional fulfillment hub {i:03d} " + ("d" * 140),
            }
            for i in range(40)
        },
        "metadata": {"currency": "USD", "as_of": "2026-12-01", "source": "ledger", "notes": "audited"},
        "totals": {"grand_rev": 78000, "grand_cost": 46800, "avg_margin": 0.4, "total_units": 3900},
    }
    _, text = observed_data.collect({"sites": mixed_sites})
    assert "OBJECT map" not in text
    assert '["metadata"]' in text and '["totals"]' in text

    # 12 homogeneous tables + 3 disjoint-schema tables must NOT collapse
    mixed_tables = {
        **{f"region_{i}": [{"id": j, "rev": j * 10, "cost": j * 6, "units": j} for j in range(5)] for i in range(12)},
        "alerts": [{"alert_id": "A1", "severity": "high", "owner": "ops", "open_days": 4}],
        "targets": [{"target_id": "T1", "goal": 99.0, "quarter": "Q4", "status": "on_track"}],
        "notes": [{"note_id": "N1", "author": "pm", "topic": "risk", "body": "monitor"}],
    }
    _, tbl_text = observed_data.collect({"tables": mixed_tables})
    assert "OBJECT map" not in tbl_text
    assert '["alerts"] is an ARRAY' in tbl_text
    assert '["targets"] is an ARRAY' in tbl_text
    assert '["notes"] is an ARRAY' in tbl_text


def test_runtime_contract_preserves_columnar_tables_and_large_mixed_scalar_kpis():
    # 14-column pandas df.to_dict(orient='list') with mixed scalar families
    columnar = {
        "order_id": [f"ORD-{i}" for i in range(10)],
        "customer": [f"Cust-{i}" for i in range(10)],
        "order_date": [f"2026-01-{i+1:02d}" for i in range(10)],
        "status": ["open", "closed"] * 5,
        "region": ["North", "South"] * 5,
        "channel": ["web", "direct"] * 5,
        "revenue": [100.0 * (i + 1) for i in range(10)],
        "cost": [60.0 * (i + 1) for i in range(10)],
        "margin_pct": [0.4 for _ in range(10)],
        "discount_pct": [0.05 for _ in range(10)],
        "units": [i + 1 for i in range(10)],
        "lead_days": [3 + i for i in range(10)],
        "is_rush": [i % 2 == 0 for i in range(10)],
        "is_billed": [True] * 10,
    }
    _, col_text = observed_data.collect({"orders_col": columnar})
    assert "OBJECT map" not in col_text
    assert '["discount_pct"] is an ARRAY' in col_text
    assert '["is_rush"] is an ARRAY' in col_text

    # 30-key mixed-type scalar summary with a >6KB methodology string (exceeding compact 6000 cap)
    large_kpis = {
        **{f"metric_{i}": i * 2.5 for i in range(15)},
        **{f"label_{i}": f"val-{i}" for i in range(13)},
        "is_audited": True,
        "methodology_note": "M" * 6500,
    }
    _, kpi_text = observed_data.collect({"summary": large_kpis})
    assert "OBJECT map" not in kpi_text
    assert '["is_audited"] = true' in kpi_text


def test_runtime_contract_syncs_total_rows_and_categoricals_for_dict_and_nested_maps():
    # 'dict' map: leading entries have empty sub-array 'rows': []; later entry has TOTAL ROWS
    by_region = {
        "Region-00": {"region": "West", "rows": []},
        "Region-01": {"region": "West", "rows": []},
        **{
            f"Region-{i:02d}": {
                "region": "East" if i % 2 == 0 else "West",
                "rows": [{"month": "2030-01", "store": "North", "category": "Books", "sales": 100, "returns": 2, "margin_pct": 30.0}],
            }
            for i in range(2, 17)
        },
        "Region-17": {"region": "North", "rows": _sales_with_totals()},
    }
    _, text = observed_data.collect({"by_region": by_region})
    assert "OBJECT map with" in text
    # Prefers rich entry with non-empty 'rows' over empty Region-00/Region-01
    assert '["Region-02"]' in text
    # Surfaces categorical 'North' / 'East' / 'West' from non-sampled entries
    assert '"North"' in text and '"East"' in text
    # Surfaces TOTAL ROWS warning from non-sampled Region-17 to stay in sync with double_counts()
    assert 'TOTAL ROWS: elements where "category" = "Total"' in text

    # 'nested_map': non-sampled outer entry contains inner list_dict with TOTAL ROWS
    nested_with_totals = {
        f"2026-{(m % 12) + 1:02d}-{m:02d}": {
            f"STORE-{s:02d}": (
                _sales_with_totals() if (m == 15 and s == 14)
                else [{"month": "2030-01", "store": f"S{s}", "category": "Books", "sales": 100, "returns": 2, "margin_pct": 30.0}]
            )
            for s in range(16)
        }
        for m in range(18)
    }
    _, nested_text = observed_data.collect({"by_month_store": nested_with_totals})
    assert "OBJECT map with" in nested_text
    assert 'TOTAL ROWS: elements where "category" = "Total"' in nested_text
