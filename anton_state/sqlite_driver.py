"""Local driver: SQLite, zero-deps, WAL, lazy TTL, conditional writes.

Stores the whole item as JSON in the `body` column; key/index/TTL values are
extracted via json_extract for queries. Physical deletion of expired items is
lazy (a separate sweep); reads filter them out, and conditional writes still
see the "zombie" — so behavior matches DynamoDB (spec §2).
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from typing import Any

from .base import DEFAULT_QUERY_LIMIT, MAX_QUERY_LIMIT, _VERSION_ATTR
from .errors import ConditionalCheckFailed, StateThrottled
from .schema import StateSchema
from .validation import check_number, check_size, check_value, validate_item, validate_key


class SQLiteDriver:
    def __init__(self, path: str, schema: StateSchema):
        self.path = path
        self.schema = schema
        self._pk = schema.pk.name
        self._sk = schema.sk.name if schema.sk else None
        self._ttl = schema.ttl_attribute
        self._init_db()
        # Lazy cleanup of accumulated "zombies" on startup (dev server) —
        # otherwise expired items would live forever locally.
        self.sweep_expired()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with contextlib.closing(self._connect()) as con, con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS items ("
                " pk TEXT NOT NULL, sk TEXT NOT NULL DEFAULT '',"
                " body TEXT NOT NULL, expires_at REAL,"
                " PRIMARY KEY (pk, sk))"
            )
            # Highest version a removed row ever had. A recreated row must start
            # above it, or a stale writer holding the old `if_version` would match
            # the new row (ABA). Entries live only while the row is absent.
            con.execute(
                "CREATE TABLE IF NOT EXISTS tombstones ("
                " pk TEXT NOT NULL, sk TEXT NOT NULL DEFAULT '',"
                " v INTEGER NOT NULL, PRIMARY KEY (pk, sk))"
            )

    # --- helpers ---
    def _sk_value(self, sk: str | None) -> str:
        return "" if self._sk is None else (sk or "")

    @staticmethod
    def _tomb_floor(con: sqlite3.Connection, pk: str, sk: str) -> int:
        row = con.execute("SELECT v FROM tombstones WHERE pk=? AND sk=?", (pk, sk)).fetchone()
        return row["v"] if row else 0

    @staticmethod
    def _record_tomb(con: sqlite3.Connection, pk: str, sk: str, v: int) -> None:
        con.execute(
            "INSERT INTO tombstones (pk, sk, v) VALUES (?,?,?) "
            "ON CONFLICT(pk, sk) DO UPDATE SET v=max(v, excluded.v)",
            (pk, sk, v),
        )

    @staticmethod
    def _clear_tomb(con: sqlite3.Connection, pk: str, sk: str) -> None:
        con.execute("DELETE FROM tombstones WHERE pk=? AND sk=?", (pk, sk))

    def _expires_of(self, item: dict) -> float | None:
        if self._ttl and self._ttl in item:
            return float(item[self._ttl])
        return None

    def _row_to_item(self, row: sqlite3.Row) -> dict:
        return json.loads(row["body"])

    # --- Driver protocol ---
    def get(self, pk: str, sk: str | None, *, consistent: bool) -> dict | None:
        validate_key(pk, sk, self.schema)
        now = time.time()
        with contextlib.closing(self._connect()) as con:
            row = con.execute(
                "SELECT body, expires_at FROM items WHERE pk=? AND sk=?",
                (pk, self._sk_value(sk)),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] is not None and row["expires_at"] < now:
            return None
        return json.loads(row["body"])

    def put(self, item: dict, *, if_not_exists: bool, if_version: int | None) -> None:
        validate_item(item, self.schema)
        pk = item[self._pk]
        sk = self._sk_value(item.get(self._sk) if self._sk else None)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute(
                "SELECT body, expires_at FROM items WHERE pk=? AND sk=?", (pk, sk)
            ).fetchone()
            now = time.time()
            expired = (
                existing is not None
                and existing["expires_at"] is not None
                and existing["expires_at"] < now
            )
            cur = json.loads(existing["body"]) if existing else None
            if if_not_exists and existing is not None:
                raise ConditionalCheckFailed(f"item already exists: {pk}/{sk}")
            if if_version is not None:
                live = cur if (cur is not None and not expired) else None
                if live is None or live.get(_VERSION_ATTR) != if_version:
                    raise ConditionalCheckFailed(
                        f"version mismatch on {pk}/{sk}: expected {if_version}"
                    )
            # Server-managed version: never trust a client-supplied _v. Strictly
            # monotonic to prevent ABA lost-update even within the same millisecond
            # or after optimistic writes overtake wall-clock millis.
            stored = {k: v for k, v in item.items() if k != _VERSION_ATTR}
            prev_v = max(
                cur.get(_VERSION_ATTR, 0) if cur is not None else 0,
                self._tomb_floor(con, pk, sk),
            )
            stored[_VERSION_ATTR] = (
                (if_version + 1)
                if if_version is not None
                else max(prev_v + 1, int(now * 1000))
            )
            body = json.dumps(stored, separators=(",", ":"), ensure_ascii=False)
            expires = self._expires_of(stored)
            con.execute(
                "INSERT INTO items (pk, sk, body, expires_at) VALUES (?,?,?,?) "
                "ON CONFLICT(pk, sk) DO UPDATE SET body=excluded.body, expires_at=excluded.expires_at",
                (pk, sk, body, expires),
            )
            self._clear_tomb(con, pk, sk)
            con.commit()
        except sqlite3.OperationalError as e:
            con.rollback()
            raise StateThrottled(str(e)) from e
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def delete(self, pk: str, sk: str | None, *, if_version: int | None) -> None:
        validate_key(pk, sk, self.schema)
        skv = self._sk_value(sk)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            existing = con.execute(
                "SELECT body, expires_at FROM items WHERE pk=? AND sk=?", (pk, skv)
            ).fetchone()
            if if_version is not None:
                expired = (
                    existing is not None
                    and existing["expires_at"] is not None
                    and existing["expires_at"] < time.time()
                )
                cur = json.loads(existing["body"]) if (existing and not expired) else None
                if cur is None or cur.get(_VERSION_ATTR) != if_version:
                    raise ConditionalCheckFailed(
                        f"version mismatch on {pk}/{skv}: expected {if_version}"
                    )
            if existing is not None:
                self._record_tomb(con, pk, skv, json.loads(existing["body"]).get(_VERSION_ATTR, 0))
            con.execute("DELETE FROM items WHERE pk=? AND sk=?", (pk, skv))
            con.commit()
        except sqlite3.OperationalError as e:
            con.rollback()
            raise StateThrottled(str(e)) from e
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def query(
        self,
        pk: str,
        *,
        sk_prefix: str | None,
        filters: dict[str, Any] | None,
        consistent: bool,
        limit: int | None,
    ) -> list[dict]:
        now = time.time()
        where = ["(expires_at IS NULL OR expires_at >= ?)", "pk = ?"]
        params: list[Any] = [now, pk]
        if sk_prefix is not None:
            # Literal prefix match (NOT `LIKE`): '%' and '_' in the prefix are
            # LIKE wildcards — an underscore in a collection name like
            # "user_settings#" would over-match — while DynamoDB begins_with is
            # literal. substr keeps local and cloud identical.
            where.append("substr(sk, 1, length(?)) = ?")
            params += [sk_prefix, sk_prefix]

        if filters:
            for k, v in filters.items():
                where.append("json_extract(body, '$.' || ?) = ?")
                params += [k, v]

        # Bounded exactly like the cloud broker: an absent limit means "the
        # default cap", never "every row". Diverging here is the local-vs-
        # published mismatch ENG-704 exists to avoid — a collection over the cap
        # would otherwise return everything locally and silently truncate in prod.
        sql = "SELECT body FROM items WHERE " + " AND ".join(where) + " ORDER BY pk, sk"
        sql += " LIMIT ?"
        params.append(DEFAULT_QUERY_LIMIT if limit is None else max(0, min(limit, MAX_QUERY_LIMIT)))

        with contextlib.closing(self._connect()) as con:
            rows = con.execute(sql, params).fetchall()
        return [json.loads(r["body"]) for r in rows]

    def _rmw(self, pk, sk, mutate):
        """Read-modify-write one item atomically; `mutate(item)->item` runs inside the txn.

        Partial mutation: unlike put, this does NOT run validate_item and does
        NOT synthesise the logical pk/sk attributes — mirroring the schema-agnostic
        broker (plan #2), where increment/update on an absent item create a minimal
        item (mutated field + _v) without the logical key attributes. Callers
        (increment/update) still type-check their inputs up front, and the
        mutated item is size-capped here, same as put.

        An EXPIRED row reads as absent here, matching get/query (physical
        deletion is lazy, so the "zombie" is still on disk). Without that, an
        expired counter would resume from a value the reads pretend is gone —
        jumping from "missing" straight to old_value + 1. The cloud broker
        enforces the same rule with a TTL condition on update_item.
        """
        skv = self._sk_value(sk)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT body, expires_at FROM items WHERE pk=? AND sk=?", (pk, skv)
            ).fetchone()
            expired = (row is not None and row["expires_at"] is not None
                       and row["expires_at"] < time.time())
            item = json.loads(row["body"]) if (row and not expired) else {}
            # An absent item resumes above any version a prior row of this key had
            # (an expired zombie or a deleted row), never from zero.
            floor = self._tomb_floor(con, pk, skv)
            if row and expired:
                floor = max(floor, json.loads(row["body"]).get(_VERSION_ATTR, 0))
            item = mutate(item)
            check_size(item)
            item[_VERSION_ATTR] = item.get(_VERSION_ATTR, floor) + 1
            body = json.dumps(item, separators=(",", ":"), ensure_ascii=False)
            con.execute(
                "INSERT INTO items (pk, sk, body, expires_at) VALUES (?,?,?,?) "
                "ON CONFLICT(pk, sk) DO UPDATE SET body=excluded.body, expires_at=excluded.expires_at",
                (pk, skv, body, self._expires_of(item)),
            )
            self._clear_tomb(con, pk, skv)
            con.commit()
            return item
        except sqlite3.OperationalError as e:
            con.rollback()
            raise StateThrottled(str(e)) from e
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def increment(self, pk: str, sk: str | None, *, field: str, by: int | float) -> int | float:
        validate_key(pk, sk, self.schema)
        check_number(by, "increment 'by'")

        def mut(item):
            item[field] = item.get(field, 0) + by
            return item

        return self._rmw(pk, sk, mut)[field]

    def update(self, pk, sk, *, set_fields, add_fields, if_version):
        validate_key(pk, sk, self.schema)
        for v in (set_fields or {}).values():
            check_value(v)
        for k, v in (add_fields or {}).items():
            check_number(v, f"add_fields[{k!r}]")

        def mut(item):
            if if_version is not None and (_VERSION_ATTR not in item or item[_VERSION_ATTR] != if_version):
                raise ConditionalCheckFailed(f"version mismatch on {pk}/{sk}: expected {if_version}")
            for k, v in (set_fields or {}).items():
                item[k] = v
            for k, v in (add_fields or {}).items():
                item[k] = item.get(k, 0) + v
            return item

        return self._rmw(pk, sk, mut)

    def sweep_expired(self) -> int:
        """Lazy physical cleanup of expired items (not called on the hot path)."""
        now = time.time()
        with contextlib.closing(self._connect()) as con, con:
            con.execute(
                "INSERT INTO tombstones (pk, sk, v) "
                "SELECT pk, sk, COALESCE(json_extract(body, '$._v'), 0) FROM items "
                "WHERE expires_at IS NOT NULL AND expires_at < ? "
                "ON CONFLICT(pk, sk) DO UPDATE SET v=max(v, excluded.v)",
                (now,),
            )
            cur = con.execute(
                "DELETE FROM items WHERE expires_at IS NOT NULL AND expires_at < ?", (now,)
            )
            return cur.rowcount
