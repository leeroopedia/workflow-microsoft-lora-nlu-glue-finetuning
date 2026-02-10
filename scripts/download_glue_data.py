#!/usr/bin/env python3
"""
Download GLUE benchmark datasets.

Downloads the standard GLUE benchmark task datasets (CoLA, SST-2, MRPC,
QQP, STS-B, MNLI, QNLI, RTE, WNLI) into a local directory.

Usage:
  python scripts/download_glue_data.py --data_dir glue_data --tasks all
  python scripts/download_glue_data.py --data_dir glue_data --tasks MNLI,SST,CoLA

Original source:
  https://gist.github.com/W4ngatang/60c2bdb54d156a41194446737ce03e2e
"""

import argparse
import logging
import os
import sys
import urllib.request
import zipfile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TASKS = ["CoLA", "SST", "MRPC", "QQP", "STS", "MNLI", "SNLI", "QNLI", "RTE", "WNLI", "diagnostic"]

TASK2PATH = {
    "CoLA": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FCoLA.zip?alt=media&token=46d5e637-3411-4188-bc44-5809b5bfb5f4",
    "SST": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FSST-2.zip?alt=media&token=aabc5f6b-e466-44a2-b9b4-cf6337f84ac8",
    "MRPC": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2Fmrpc_dev_ids.tsv?alt=media&token=ec5c0836-31d5-48f4-b431-7480817f1adc",
    "QQP": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FQQP.zip?alt=media&token=700c6acf-160d-4d89-81d1-de4191d02cb5",
    "STS": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FSTS-B.zip?alt=media&token=bddb94a7-8706-4e0d-a694-1109e12273b5",
    "MNLI": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FMNLI.zip?alt=media&token=50329ea1-e339-40e2-809c-10c40afff3ce",
    "SNLI": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FSNLI.zip?alt=media&token=4afcfbb2-ff0c-4b2d-a09a-dbf07926f4df",
    "QNLI": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FQNLIv2.zip?alt=media&token=6fdcf570-0fc5-4631-8456-9505272d1601",
    "RTE": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FRTE.zip?alt=media&token=5efa7e85-a0bb-4f19-8ea2-9e1840f077fb",
    "WNLI": "https://firebasestorage.googleapis.com/v0/b/mtl-sentence-representations.appspot.com/o/data%2FWNLI.zip?alt=media&token=068ad0a0-ded7-4bd7-99a5-5e00222e0faf",
    "diagnostic": "https://storage.googleapis.com/mtl-sentence-representations.appspot.com/tsvsWithoutLabels%2FAX.tsv?GoogleAccessId=firebase-adminsdk-0khhl@mtl-sentence-representations.iam.gserviceaccount.com&Expires=2498860800&Signature=DuQ2CSPt2Yfre0C%2BiISrVYrIFaZH1Lc7hBVZDD4ZyR7fZYOMNOUGpi8QxBmTNOrNPjR3z1cggo7WXFfrgECP6FBJSsURv8Ybrue8Ypt%2FTPxbuJ0Xc2FhDi%2BarnecCBFO77RSbfuz%2Bs95hRrYhTnByqu3U%2FYZPaj3tZt5QdfpH2IUROY8LiBXoXS46LE%2FgOQc%2FKN%2BA9SoscRDYsnxHfG0IjXGwHN%2Bf88q6hOmAxeNPx6moDulUF6XMUAaXCSFU%2BnRO2RDL9CapWxj%2BDl7syNyHhB7987hZ80B%2FwFkQ3MEs8auvt5XW1%2Bd4aCU7ytgM69r8JDCwibfhZxpaa4gd50QXQ%3D%3D",
}

MRPC_TRAIN = "https://dl.fbaipublicfiles.com/senteval/senteval_data/msr_paraphrase_train.txt"
MRPC_TEST = "https://dl.fbaipublicfiles.com/senteval/senteval_data/msr_paraphrase_test.txt"


def download_and_extract(task: str, data_dir: str) -> None:
    """Download and extract a single GLUE task dataset."""
    logger.info("Downloading %s...", task)
    data_file = os.path.join(data_dir, f"{task}.zip")
    urllib.request.urlretrieve(TASK2PATH[task], data_file)
    with zipfile.ZipFile(data_file) as zf:
        zf.extractall(data_dir)
    os.remove(data_file)
    logger.info("  %s complete.", task)


def format_mrpc(data_dir: str, path_to_data: str = "") -> None:
    """Download and format the MRPC dataset."""
    logger.info("Processing MRPC...")
    mrpc_dir = os.path.join(data_dir, "MRPC")
    os.makedirs(mrpc_dir, exist_ok=True)

    if path_to_data:
        mrpc_train_file = os.path.join(path_to_data, "msr_paraphrase_train.txt")
        mrpc_test_file = os.path.join(path_to_data, "msr_paraphrase_test.txt")
    else:
        mrpc_train_file = os.path.join(mrpc_dir, "msr_paraphrase_train.txt")
        mrpc_test_file = os.path.join(mrpc_dir, "msr_paraphrase_test.txt")
        urllib.request.urlretrieve(MRPC_TRAIN, mrpc_train_file)
        urllib.request.urlretrieve(MRPC_TEST, mrpc_test_file)

    urllib.request.urlretrieve(TASK2PATH["MRPC"], os.path.join(mrpc_dir, "dev_ids.tsv"))

    dev_ids = []
    with open(os.path.join(mrpc_dir, "dev_ids.tsv"), encoding="utf8") as f:
        for row in f:
            dev_ids.append(row.strip().split("\t"))

    with (
        open(mrpc_train_file, encoding="utf8") as data_fh,
        open(os.path.join(mrpc_dir, "train.tsv"), "w", encoding="utf8") as train_fh,
        open(os.path.join(mrpc_dir, "dev.tsv"), "w", encoding="utf8") as dev_fh,
    ):
        header = data_fh.readline()
        train_fh.write(header)
        dev_fh.write(header)
        for row in data_fh:
            label, id1, id2, s1, s2 = row.strip().split("\t")
            if [id1, id2] in dev_ids:
                dev_fh.write(f"{label}\t{id1}\t{id2}\t{s1}\t{s2}\n")
            else:
                train_fh.write(f"{label}\t{id1}\t{id2}\t{s1}\t{s2}\n")

    with (
        open(mrpc_test_file, encoding="utf8") as data_fh,
        open(os.path.join(mrpc_dir, "test.tsv"), "w", encoding="utf8") as test_fh,
    ):
        header = data_fh.readline()
        test_fh.write("index\t#1 ID\t#2 ID\t#1 String\t#2 String\n")
        for idx, row in enumerate(data_fh):
            label, id1, id2, s1, s2 = row.strip().split("\t")
            test_fh.write(f"{idx}\t{id1}\t{id2}\t{s1}\t{s2}\n")

    logger.info("  MRPC complete.")


def download_diagnostic(data_dir: str) -> None:
    """Download the GLUE diagnostic dataset."""
    logger.info("Downloading diagnostic...")
    diag_dir = os.path.join(data_dir, "diagnostic")
    os.makedirs(diag_dir, exist_ok=True)
    urllib.request.urlretrieve(TASK2PATH["diagnostic"], os.path.join(diag_dir, "diagnostic.tsv"))
    logger.info("  Diagnostic complete.")


def get_tasks(task_names: str) -> list:
    """Parse task name string into a list of tasks."""
    names = task_names.split(",")
    if "all" in names:
        return TASKS
    for name in names:
        if name not in TASKS:
            raise ValueError(f"Unknown task: {name}. Available: {', '.join(TASKS)}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download GLUE benchmark datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="glue_data",
        help="Directory to save datasets to (default: glue_data).",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="all",
        help="Comma-separated list of tasks to download, or 'all' (default: all).",
    )
    parser.add_argument(
        "--path_to_mrpc",
        type=str,
        default="",
        help="Path to local MRPC data directory (optional).",
    )
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    tasks = get_tasks(args.tasks)

    for task in tasks:
        if task == "MRPC":
            format_mrpc(args.data_dir, args.path_to_mrpc)
        elif task == "diagnostic":
            download_diagnostic(args.data_dir)
        else:
            download_and_extract(task, args.data_dir)

    logger.info("All downloads complete. Data saved to: %s", args.data_dir)


if __name__ == "__main__":
    main()
