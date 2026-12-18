"""Read actual SQLite schemas and, on request, audit the cardinality of a join."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def quote(s):
    return '"' + s.replace('"', '""') + '"'


def inspect(conn, join=None):
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]
    schema = {
        t: [r[1] for r in conn.execute(f"PRAGMA table_info({quote(t)})")]
        for t in tables
    }
    if not join:
        return schema
    left, right, names = join
    keys = names.split(",")
    for table in (left, right):
        if table not in schema or not set(keys).issubset(schema[table]):
            raise ValueError(f"Check columns for {table}: {schema.get(table)}")
    match = " AND ".join(f"l.{quote(k)} = r.{quote(k)}" for k in keys)
    # Group by left input row identity, including duplicate keys and NULLs.
    # A row number also works on WITHOUT ROWID tables.
    number = "__audit_row"
    while number.lower() in {k.lower() for k in schema[left]}:
        number += "_"
    columns = ", ".join(map(quote, keys))
    sql = f"""
        WITH __audit_matches AS (
          SELECT l.{number}, count(r.{quote(keys[0])}) AS matched
          FROM (SELECT row_number() OVER () AS {number}, {columns} FROM {quote(left)}) AS l
          LEFT JOIN {quote(right)} AS r ON {match}
          GROUP BY l.{number}
        )
        SELECT count(*) AS left_rows,
               coalesce(sum(matched>0),0) AS matched_left_rows,
               coalesce(sum(matched>1),0) AS multiplied_left_rows,
               coalesce(sum(max(matched,1)),0) AS left_join_rows,
               coalesce(max(matched),0) AS max_matches
        FROM __audit_matches
    """
    row = conn.execute(sql)
    return dict(zip([d[0] for d in row.description], row.fetchone()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("--join", nargs=3, metavar=("LEFT", "RIGHT", "KEYS"))
    args = p.parse_args()
    with closing(
        sqlite3.connect(args.db.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("PRAGMA query_only = ON")
        print(json.dumps(inspect(db, args.join), ensure_ascii=False, indent=2))
