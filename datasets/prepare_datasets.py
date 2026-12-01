#!/usr/bin/env python3
# Downloads and prepares the datasets of the experiments into this directory.
# Usage: python3 datasets/prepare_datasets.py [all | real | tpch | tpcds | <real dataset name> ...]
# A dataset whose output already exists is skipped.
import argparse
import csv
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.sax
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SCALE_FACTOR = 10

TPCH_REPO = "https://github.com/electrum/tpch-dbgen.git"
TPCH_TABLES = ["customer", "orders", "lineitem", "part", "supplier", "partsupp", "nation"]

TPCDS_REPO = "https://github.com/gregrahn/tpcds-kit.git"
TPCDS_TABLES = ["date_dim", "store_sales", "catalog_sales", "inventory"]
TPCDS_CHUNKS = 8

SNAP = "https://snap.stanford.edu/data/"


################################################################################
# Output format
################################################################################

def write_table(out_dir, columns):
    # Writes the int32 columns {name: array} as <name>.i32 plus schema.json.
    out_dir.mkdir(parents=True, exist_ok=True)
    num_rows = len(next(iter(columns.values())))
    schema = {"num_rows": int(num_rows), "columns": {}}
    for name, values in columns.items():
        values = np.asarray(values)
        if len(values) != num_rows:
            raise ValueError(f"column {name} has {len(values)} rows, expected {num_rows}")
        if values.size and (values.min() < np.iinfo(np.int32).min or values.max() > np.iinfo(np.int32).max):
            raise ValueError(f"column {name} exceeds the int32 range")
        np.ascontiguousarray(values, dtype=np.int32).tofile(out_dir / f"{name}.i32")
        schema["columns"][name] = {"dtype": "int32", "files": {"data": f"{name}.i32"}}
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"    {out_dir.name}: {num_rows:,} rows")


def read_edge_list(path):
    # SNAP edge list: '#' comment lines, then one 'src dst' pair per line.
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, usecols=[0, 1], dtype=np.int64)
    return df[0].to_numpy(), df[1].to_numpy()


def drop_duplicate_pairs(src, dst):
    # Removes repeated (src, dst) pairs, keeping the first occurrence.
    df = pd.DataFrame({"src": src, "dst": dst}).drop_duplicates()
    return df["src"].to_numpy(), df["dst"].to_numpy()


################################################################################
# Real-world datasets
################################################################################

def convert_movielens(raw, out):
    with zipfile.ZipFile(raw / "ml-1m.zip") as z, z.open("ml-1m/ratings.dat") as f:
        df = pd.read_csv(f, sep="::", engine="python", header=None, usecols=[0, 1], names=["userId", "movieId"])
    write_table(out / "ratings", {"userId": df["userId"], "movieId": df["movieId"]})


def convert_hetrec(raw, out):
    with zipfile.ZipFile(raw / "hetrec2011-delicious-2k.zip") as z:
        with z.open("user_taggedbookmarks.dat") as f:
            utb = pd.read_csv(f, sep="\t", usecols=["userID", "tagID"])
        with z.open("bookmark_tags.dat") as f:
            bt = pd.read_csv(f, sep="\t", usecols=["bookmarkID", "tagID"])
    write_table(out / "user_taggedbookmarks", {"userID": utb["userID"], "tagID": utb["tagID"]})
    write_table(out / "bookmark_tags", {"bookmarkID": bt["bookmarkID"], "tagID": bt["tagID"]})


def convert_slashdot(raw, out):
    src, dst = read_edge_list(raw / "soc-Slashdot0902.txt.gz")
    write_table(out / "edges", {"src": src, "dst": dst})


def convert_amazon(raw, out):
    src, dst = read_edge_list(raw / "amazon0302.txt.gz")
    write_table(out / "edges", {"src": src, "dst": dst})


def convert_roadnet(raw, out):
    # Node IDs are renumbered 0.. in order of first appearance, over all sources and then all destinations.
    src, dst = read_edge_list(raw / "roadNet-PA.txt.gz")
    codes, _ = pd.factorize(np.concatenate([src, dst]))
    src_id, dst_id = drop_duplicate_pairs(codes[: len(src)], codes[len(src):])
    write_table(out / "edges", {"src_id": src_id, "dst_id": dst_id})


def convert_enron(raw, out):
    src, dst = drop_duplicate_pairs(*read_edge_list(raw / "email-Enron.txt.gz"))
    write_table(out / "edges", {"src_id": src, "dst_id": dst})


def convert_twitter(raw, out):
    src, dst = drop_duplicate_pairs(*read_edge_list(raw / "twitter_combined.txt.gz"))
    write_table(out / "edges", {"src_id": src, "dst_id": dst})


DBLP_MIN_YEAR = 2020
DBLP_PUBLICATION_TAGS = {"article", "inproceedings", "proceedings", "book", "incollection", "phdthesis", "mastersthesis"}


class DBLPHandler(xml.sax.ContentHandler):
    def __init__(self):
        super().__init__()
        self.current_tag = ""
        self.in_publication = False
        self.key = None
        self.year = 0
        self.authors = []
        self.pairs = []

    def startElement(self, tag, attributes):
        self.current_tag = tag
        if tag in DBLP_PUBLICATION_TAGS:
            self.in_publication = True
            self.key = attributes.get("key")
            self.authors = []
            self.year = 0

    def characters(self, content):
        if not self.in_publication:
            return
        if self.current_tag == "author":
            self.authors.append(content.strip())
        elif self.current_tag == "year":
            try:
                self.year = int(content.strip())
            except ValueError:
                pass

    def endElement(self, tag):
        if tag in DBLP_PUBLICATION_TAGS:
            if self.year >= DBLP_MIN_YEAR and len(self.authors) >= 2:
                self.pairs.extend((author, self.key) for author in self.authors if author)
            self.in_publication = False


def convert_dblp(raw, out):
    # (author, publication) of the publications from 2020 on; IDs are ranks of the sorted names and keys.
    handler = DBLPHandler()
    parser = xml.sax.make_parser()
    parser.setContentHandler(handler)
    parser.setFeature(xml.sax.handler.feature_external_ges, False)
    with gzip.open(raw / "dblp-2026-01-01.xml.gz", "rt", encoding="utf-8") as f:
        parser.parse(f)
    df = pd.DataFrame(handler.pairs, columns=["author", "key"])
    del handler.pairs
    author_id, _ = pd.factorize(df["author"], sort=True)
    paper_id, _ = pd.factorize(df["key"], sort=True)
    write_table(out / "edges", {"author_id": author_id, "paper_id": paper_id})


def convert_protein(raw, out):
    # Links with combined_score >= 700, proteins renumbered 0.. in order of first appearance.
    # Every link is also emitted reversed (except self links).
    df = pd.read_csv(raw / "9606.protein.links.v12.0.txt.gz", sep=" ")
    df = df[df["combined_score"] >= 700]
    codes, _ = pd.factorize(np.column_stack([df["protein1"].to_numpy(), df["protein2"].to_numpy()]).ravel())
    u, v = codes[0::2], codes[1::2]
    pairs = np.stack([np.column_stack([u, v]), np.column_stack([v, u])], axis=1).reshape(-1, 2)
    keep = np.column_stack([np.ones_like(u, dtype=bool), u != v]).ravel()
    pairs = pairs[keep]
    write_table(out / "edges", {"protein1_id": pairs[:, 0], "protein2_id": pairs[:, 1]})


def convert_words(raw, out):
    # (docID, wordID, count) triples after a three-line header; IDs become 0-based.
    df = pd.read_csv(raw / "docword.nips.txt.gz", sep=" ", skiprows=3, header=None, usecols=[0, 1], dtype=np.int64)
    write_table(out / "edges", {"doc_id": df[0] - 1, "word_id": df[1] - 1})


def convert_jokes(raw, out):
    # One row per user: the number of rated jokes, then 100 ratings (99 = not rated).
    try:
        import xlrd  # noqa: F401  (pandas needs it for .xls)
    except ImportError:
        raise RuntimeError("Jokes needs the xlrd package to read .xls files: pip install xlrd")
    with zipfile.ZipFile(raw / "jester-data-1.zip") as z:
        matrix = pd.read_excel(io.BytesIO(z.read("jester-data-1.xls")), header=None).to_numpy()
    rated = matrix[:, 1:101].astype(np.float32) != 99.0
    user_id, joke_id = np.nonzero(rated)
    write_table(out / "edges", {"user_id": user_id, "joke_id": joke_id})


def imdb_ids(values, prefix):
    if not values.str.startswith(prefix).all():
        raise ValueError(f"unexpected IMDb identifier (expected prefix {prefix})")
    return values.str.slice(len(prefix)).astype(np.int64)


def convert_imdb(raw, out):
    # person_movie(pid, mid): actors and actresses of non-adult movies.
    read = dict(sep="\t", quoting=csv.QUOTE_NONE, dtype=str, na_filter=False)
    titles = pd.read_csv(raw / "title.basics.tsv.gz", usecols=["tconst", "titleType", "isAdult"], **read)
    movies = titles[(titles["titleType"] == "movie") & (titles["isAdult"] == "0")]
    allowed = pd.Index(imdb_ids(movies["tconst"], "tt"))
    del titles, movies
    pid, mid = [], []
    for chunk in pd.read_csv(raw / "title.principals.tsv.gz", usecols=["tconst", "nconst", "category"], chunksize=5_000_000, **read):
        chunk = chunk[chunk["category"].isin(["actor", "actress"])]
        movie = imdb_ids(chunk["tconst"], "tt")
        chunk, movie = chunk[movie.isin(allowed)], movie[movie.isin(allowed)]
        pid.append(imdb_ids(chunk["nconst"], "nm").to_numpy())
        mid.append(movie.to_numpy())
    write_table(out / "person_movie", {"pid": np.concatenate(pid), "mid": np.concatenate(mid)})


# Dataset name -> output directory, bin directory (the --path of the run scripts), converter and sources.
DATASETS = {
    "movielens": dict(dir="MovieLens_1M", bin="ml-1m_bin", convert=convert_movielens, sources=[
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip"]),
    "hetrec": dict(dir="HetRec", bin="hetrec2011-delicious-2k_bin", convert=convert_hetrec, sources=[
        "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-delicious-2k.zip"]),
    "slashdot": dict(dir="Slashdot", bin="Slashdot0902_bin", convert=convert_slashdot, sources=[
        SNAP + "soc-Slashdot0902.txt.gz"]),
    "amazon": dict(dir="Amazon", bin="amazon0302_bin", convert=convert_amazon, sources=[
        SNAP + "amazon0302.txt.gz"]),
    "roadnet": dict(dir="roadNet", bin="roadnet_pa_processed_bin", convert=convert_roadnet, sources=[
        SNAP + "roadNet-PA.txt.gz"]),
    "dblp": dict(dir="DBLP", bin="dblp_processed_2020_bin", convert=convert_dblp, sources=[
        "https://drops.dagstuhl.de/storage/artifacts/dblp/xml/2026/dblp-2026-01-01.xml.gz"]),
    "enron": dict(dir="Enron", bin="email-Enron_bin", convert=convert_enron, sources=[
        SNAP + "email-Enron.txt.gz"]),
    "protein": dict(dir="Protein", bin="Protein_bin", convert=convert_protein, sources=[
        "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"]),
    "words": dict(dir="Words", bin="docword_nips_bin", convert=convert_words, sources=[
        "https://archive.ics.uci.edu/ml/machine-learning-databases/bag-of-words/docword.nips.txt.gz"]),
    "jokes": dict(dir="Jokes", bin="jester-data-1.xls_bin", convert=convert_jokes, sources=[
        "https://goldberg.berkeley.edu/jester-data/jester-data-1.zip"]),
    "twitter": dict(dir="Twitter", bin="twitter_bin", convert=convert_twitter, sources=[
        SNAP + "twitter_combined.txt.gz"]),
    "imdb": dict(dir="IMDB", bin="imdb_bin", convert=convert_imdb, sources=[
        "https://datasets.imdbws.com/title.basics.tsv.gz",
        "https://datasets.imdbws.com/title.principals.tsv.gz"]),
}


class DownloadError(Exception):
    pass


def download(url, raw_dir):
    # Downloads a source URL into raw_dir unless it is already there.
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"    downloading {url}")
        part = path.with_name(path.name + ".part")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "gjp-dataset-preparation"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
        except Exception as e:  # network errors, HTTP errors, timeouts
            part.unlink(missing_ok=True)
            raise DownloadError(f"{url}: {e}")
        part.rename(path)


def prepare_real(name):
    spec = DATASETS[name]
    base = ROOT / spec["dir"]
    out = base / spec["bin"]
    if out.is_dir():
        print(f"[skip] {name}: {out} exists")
        return "exists"
    print(f"[{name}]")
    for url in spec["sources"]:
        download(url, base / "raw")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    spec["convert"](base / "raw", tmp)
    tmp.rename(out)
    return "done"


################################################################################
# TPC-H and TPC-DS
################################################################################

def run(cmd, cwd, env=None, quiet=False):
    # quiet hides the output (compiler warnings) unless the command fails.
    print("    $ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=quiet, text=True)
    if result.returncode != 0:
        if quiet:
            print(result.stdout + result.stderr)
        raise RuntimeError(f"command failed: {' '.join(cmd)}")


def clone(repo, dest):
    if not dest.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--quiet", "--depth", "1", repo, str(dest)], cwd=dest.parent)


def prepare_tpch():
    out = ROOT / f"tpch_sf{SCALE_FACTOR}"
    if out.is_dir():
        print(f"[skip] tpch: {out} exists")
        return "exists"
    print("[tpch]")
    src = ROOT / "tpc_tools" / "tpch-dbgen"
    clone(TPCH_REPO, src)
    run(["make", "-s", "dbgen"], cwd=src, quiet=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    env = {**os.environ, "DSS_PATH": str(tmp), "DSS_CONFIG": str(src)}
    run(["./dbgen", "-q", "-f", "-s", str(SCALE_FACTOR)], cwd=src, env=env)
    for path in tmp.iterdir():
        if path.stem not in TPCH_TABLES:
            path.unlink()
    tmp.rename(out)
    return "done"


def prepare_tpcds():
    out = ROOT / f"tpcDS_SF{SCALE_FACTOR}"
    if out.is_dir():
        print(f"[skip] tpcds: {out} exists")
        return "exists"
    print("[tpcds]")
    src = ROOT / "tpc_tools" / "tpcds-kit"
    clone(TPCDS_REPO, src)
    # -fcommon: the kit defines globals in several translation units, which GCC 10 and later reject by default.
    run(["make", "-s", "OS=LINUX", "LINUX_CFLAGS=-g -Wall -fcommon", "dsdgen", "tpcds.idx"], cwd=src / "tools", quiet=True)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for table in TPCDS_TABLES:
        command = ["./dsdgen", "-SCALE", str(SCALE_FACTOR), "-DIR", str(tmp), "-TABLE", table, "-FORCE", "-QUIET", "Y"]
        if table == "date_dim":
            run(command, cwd=src / "tools")
            continue
        # Fact tables are generated as parallel chunks; concatenated in order they equal a serial run.
        print(f"    $ {' '.join(command)} -PARALLEL {TPCDS_CHUNKS} -CHILD 1..{TPCDS_CHUNKS}")
        children = [subprocess.Popen(command + ["-PARALLEL", str(TPCDS_CHUNKS), "-CHILD", str(k)], cwd=src / "tools")
                    for k in range(1, TPCDS_CHUNKS + 1)]
        if any(child.wait() != 0 for child in children):
            raise RuntimeError(f"dsdgen failed for {table}")
        with open(tmp / f"{table}.dat", "wb") as f:
            for k in range(1, TPCDS_CHUNKS + 1):
                part = tmp / f"{table}_{k}_{TPCDS_CHUNKS}.dat"
                with open(part, "rb") as p:
                    shutil.copyfileobj(p, f, 1 << 24)
                part.unlink()
    for path in tmp.iterdir():  # child tables (store_returns, catalog_returns) are generated too but not read
        if path.stem not in TPCDS_TABLES:
            path.unlink()
    tmp.rename(out)
    return "done"


################################################################################
# Main
################################################################################

def main():
    parser = argparse.ArgumentParser(description="Downloads and prepares the datasets of the experiments.")
    parser.add_argument("targets", nargs="*", default=["all"],
                        help="all, real, tpch, tpcds or real dataset names: " + ", ".join(DATASETS))
    args = parser.parse_args()

    names = []
    for target in args.targets:
        expanded = {"all": list(DATASETS) + ["tpch", "tpcds"], "real": list(DATASETS)}.get(target, [target])
        for name in expanded:
            if name not in DATASETS and name not in ("tpch", "tpcds"):
                parser.error(f"unknown dataset {name}")
            if name not in names:
                names.append(name)

    results = {}
    for name in names:
        start = time.time()
        try:
            if name == "tpch":
                results[name] = prepare_tpch()
            elif name == "tpcds":
                results[name] = prepare_tpcds()
            else:
                results[name] = prepare_real(name)
            if results[name] == "done":
                print(f"    done in {time.time() - start:.0f} s")
        except DownloadError as e:
            print(f"[skip] {name}: download failed ({e})")
            results[name] = "skipped (download failed)"
        except Exception as e:
            print(f"[fail] {name}: {e}")
            results[name] = f"failed ({e})"

    print("\nSummary")
    for name, result in results.items():
        print(f"  {name:10s} {result}")
    return 1 if any(r.startswith("failed") for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
