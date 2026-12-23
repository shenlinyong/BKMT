"""Write the simulated data as PLINK files and a phenotype table, for trying the command line."""
import sys

import numpy as np
import pandas as pd

from simulate import simulate


def write_bed(prefix, geno, chrom, pos):
    m, n = geno.shape
    code = np.array([3, 2, 0], dtype=np.uint8)[geno]  # copies of A1: 0 -> 11, 1 -> 10, 2 -> 00
    pad = (-n) % 4
    code = np.pad(code, ((0, 0), (0, pad)))
    packed = (code[:, 0::4] | code[:, 1::4] << 2 | code[:, 2::4] << 4 | code[:, 3::4] << 6).astype(np.uint8)
    with open(prefix + ".bed", "wb") as fh:
        fh.write(b"\x6c\x1b\x01")
        fh.write(packed.tobytes())
    pd.DataFrame({"chr": chrom, "snp": [f"snp{i}" for i in range(m)], "cm": 0, "pos": pos, "a1": "A", "a2": "G"}).to_csv(prefix + ".bim", sep="\t", header=False, index=False)
    pd.DataFrame({"fid": [f"id{i}" for i in range(n)], "iid": [f"id{i}" for i in range(n)], "pat": 0, "mat": 0, "sex": 0, "pheno": -9}).to_csv(prefix + ".fam", sep="\t", header=False, index=False)


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else "demo"
    geno, chrom, pos, y, Z = simulate()
    write_bed(prefix, geno, chrom, pos)
    ph = pd.DataFrame(Z, columns=[f"aux{i + 1}" for i in range(Z.shape[1])])
    ph.insert(0, "trait", y)
    ph.insert(0, "batch", np.arange(len(y)) % 3)
    ph.insert(0, "id", [f"id{i}" for i in range(len(y))])
    ph.to_csv(prefix + ".pheno.tsv", sep="\t", index=False)
    print("wrote", prefix + ".bed/.bim/.fam and", prefix + ".pheno.tsv")
