import pytest
from hypothesis import given
from hypothesis import strategies as st

from datagate.connectors.remote.resolver import resolve
from datagate.core.errors import DataGateError, UnsupportedSource

CASES = [
    ("hf://datasets/org/name", "huggingface", "org/name", "main", None),
    ("hf://datasets/org/name@v1.0/data/train", "huggingface", "org/name", "v1.0", "data/train"),
    ("https://huggingface.co/datasets/org/name", "huggingface", "org/name", "main", None),
    ("https://huggingface.co/datasets/org/name/tree/dev/sub", "huggingface", "org/name", "dev", "sub"),
    ("https://huggingface.co/datasets/org/name/resolve/main/data/x.parquet", "huggingface", "org/name", "main",
     "data/x.parquet"),
    ("huggingface.co/datasets/org/name", "huggingface", "org/name", "main", None),
]


@pytest.mark.parametrize("url,provider,repo,rev,sub", CASES)
def test_hf_urls(url, provider, repo, rev, sub):
    spec = resolve(url)
    assert (spec.provider, spec.repo, spec.revision, spec.subpath) == (provider, repo, rev, sub)


@pytest.mark.parametrize("url,repo,kind", [
    ("https://www.kaggle.com/datasets/owner/slug", "owner/slug", "dataset"),
    ("https://kaggle.com/datasets/owner/slug/versions/3", "owner/slug", "dataset"),
    ("https://www.kaggle.com/competitions/titanic/data", "titanic", "competition"),
    ("https://www.kaggle.com/c/titanic", "titanic", "competition"),
    ("kaggle.com/datasets/owner/slug", "owner/slug", "dataset"),
])
def test_kaggle_urls(url, repo, kind):
    spec = resolve(url)
    assert (spec.provider, spec.repo, spec.kind) == ("kaggle", repo, kind)


@pytest.mark.parametrize("url,kind,fid", [
    ("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing", "file", "1AbCdEfGhIjKlMnOp"),
    ("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOp", "file", "1AbCdEfGhIjKlMnOp"),
    ("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp", "file", "1AbCdEfGhIjKlMnOp"),
    ("https://drive.google.com/drive/folders/1FolderIdXYZ123?usp=sharing", "folder", "1FolderIdXYZ123"),
    ("https://drive.google.com/drive/u/0/folders/1FolderIdXYZ123", "folder", "1FolderIdXYZ123"),
    ("https://docs.google.com/spreadsheets/d/1SheetIdABCDEF/edit#gid=0", "sheet", "1SheetIdABCDEF"),
])
def test_gdrive_urls(url, kind, fid):
    spec = resolve(url)
    assert (spec.provider, spec.kind, spec.file_id) == ("gdrive", kind, fid)


@pytest.mark.parametrize("url,provider", [
    ("https://example.com/data/train.csv", "http"),
    ("http://127.0.0.1:8000/x.parquet?token=abc", "http"),
    ("s3://bucket/key", "cloud"),
    ("gs://bucket/key", "cloud"),
    ("az://container/blob", "cloud"),
    ("./some/local/dir", "local"),
    ("/abs/path/data.csv", "local"),
    ("file:///abs/path/data.csv", "local"),
])
def test_other_providers(url, provider):
    assert resolve(url).provider == provider


def test_display_is_scrubbed():
    spec = resolve("https://user:pw@example.com/data.csv?token=SECRET&id=7")
    assert "SECRET" not in spec.display and "pw" not in spec.display and "id=7" in spec.display


@pytest.mark.parametrize("bad", ["", "ftp://host/file.csv", "https://huggingface.co/models/x",
                                 "https://www.kaggle.com/code/x/y", "https://drive.google.com/drive/my-drive"])
def test_rejects_bad_targets(bad):
    with pytest.raises(UnsupportedSource):
        resolve(bad)


@given(st.text(max_size=200))
def test_never_crashes_unexpectedly(text):
    try:
        resolve(text)
    except DataGateError:
        pass
