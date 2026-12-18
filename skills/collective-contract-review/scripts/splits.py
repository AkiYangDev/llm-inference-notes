"""Check one complete all-to-all split exchange, ordered by group rank."""
import argparse
import json
import sys


def check(data):
    ranks = data["group_ranks"]
    n = len(ranks)
    if not n or len(set(ranks)) != n or any(type(r) is not int or r < 0 for r in ranks):
        raise ValueError("expected distinct nonnegative group members")
    send, recv = data["send"], data["recv"]
    for matrix in (send,recv):
        if (len(matrix) != n or any(len(row) != n for row in matrix)
            or any(type(x) is not int or x < 0 for row in matrix for x in row)):
            raise ValueError("each matrix must be N x N nonnegative integer counts")
    errors = [dict(src=src,dst=dst,sent=send[i][j],expected=recv[j][i])
              for i,src in enumerate(ranks) for j,dst in enumerate(ranks)
              if send[i][j] != recv[j][i]]
    return dict(consistent=not errors,pairs=n*n,mismatches=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", help="path or - for stdin")
    name = p.parse_args().json
    if name == "-":
        data = json.load(sys.stdin)
    else:
        with open(name, encoding="utf-8-sig") as file:
            data = json.load(file)
    result = check(data)
    print(json.dumps(result))
    sys.exit(int(not result["consistent"]))
