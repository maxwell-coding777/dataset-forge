from dataset_forge.assets.catalog import AssetEntry, Catalog
from dataset_forge.assets.providers import text_filter


def test_has_refetches_missing_files(tmp_path):
    cat = Catalog(tmp_path)
    cat.add(AssetEntry("a", "model", "models/car/a/model.glb", "CC0-1.0", "url", cls="car", status="ok"))
    cat.add(AssetEntry("b", "model", "models/car/b/model.glb", "CC0-1.0", "url", cls="car", status="rejected"))
    assert not cat.has("a")  # catalogué mais fichier absent (clone neuf) : à retélécharger
    assert cat.has("b")      # rejeté : inutile de le retélécharger
    f = tmp_path / "models/car/a/model.glb"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert cat.has("a")
    assert not cat.has("inconnu")


def test_text_filter():
    rules = {"exclude": ["lowpoly"], "require_any": ["bike", "bicycle"], "prefer": ["city", "realistic"]}
    assert text_filter("City bike", ["realistic"], rules) == (True, 2.0)
    assert text_filter("Lowpoly bicycle", [], rules)[0] is False
    assert text_filter("Motorcycle", [], rules)[0] is False
