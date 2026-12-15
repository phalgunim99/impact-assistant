"""The traceability graph.

    (Requirement)-[:PARENT_OF]->(Requirement)
    (Requirement)-[:IMPLEMENTED_BY]->(Function)-[:CALLS]->(Function)
    (Requirement)-[:VERIFIED_BY]->(Test)

The same Cypher runs on two databases:
  * Ladybug: embedded, stored in one local file, no server (default)
  * Neo4j:   a server, with a browser UI for exploring the graph
"""
from . import config
from .ingest import parent_id

NODE_COLUMNS = {
    "Requirement": ["id", "app", "text"],
    "Function": ["id", "app", "file", "line", "doc"],
    "Test": ["id", "app", "file", "description"],
}
RELATIONS = {
    "PARENT_OF": ("Requirement", "Requirement"),
    "IMPLEMENTED_BY": ("Requirement", "Function"),
    "CALLS": ("Function", "Function"),
    "VERIFIED_BY": ("Requirement", "Test"),
}


class LadybugBackend:
    def __init__(self, path=config.LADYBUG_PATH, read_only: bool = False):
        import ladybug

        self._lb = ladybug
        # read-only, so that the API and the UI can have the file open at the same time
        self._db = ladybug.Database(str(path), read_only=read_only)

    def run(self, query: str, **params) -> list[dict]:
        # One connection per query keeps this safe under a threaded web server.
        result = self._lb.Connection(self._db).execute(query, params)
        names = result.get_column_names()
        return [dict(zip(names, row)) for row in result.get_all()]

    def create_schema(self) -> None:
        for label, cols in NODE_COLUMNS.items():
            spec = ", ".join(f"{c} {'INT64' if c == 'line' else 'STRING'}" for c in cols)
            self.run(f"CREATE NODE TABLE IF NOT EXISTS {label}({spec}, PRIMARY KEY (id))")
        for rel, (a, b) in RELATIONS.items():
            self.run(f"CREATE REL TABLE IF NOT EXISTS {rel}(FROM {a} TO {b})")

    def close(self) -> None:
        self._db.close()


class Neo4jBackend:
    def __init__(self):
        from neo4j import GraphDatabase

        self._driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
        )

    def run(self, query: str, **params) -> list[dict]:
        with self._driver.session() as session:
            return [record.data() for record in session.run(query, **params)]

    def create_schema(self) -> None:
        for label in NODE_COLUMNS:
            self.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    def close(self) -> None:
        self._driver.close()


def open_backend(read_only: bool = True):
    if config.GRAPH_BACKEND == "neo4j":
        return Neo4jBackend()
    if config.GRAPH_BACKEND == "ladybug":
        return LadybugBackend(read_only=read_only)
    raise ValueError(f"Unknown GRAPH_BACKEND: {config.GRAPH_BACKEND}")


class TraceGraph:
    """Every graph question the agents can ask, as one fixed Cypher query each.

    The LLM never writes Cypher. That way a bad model answer can't read or
    change anything unexpected, and the same question always gives the same result.
    """

    def __init__(self, backend=None):
        self.db = backend or open_backend()

    def load(self, data: dict) -> None:
        self.db.create_schema()
        for label in NODE_COLUMNS:  # start clean so that a rebuild leaves nothing stale
            self.db.run(f"MATCH (n:{label}) DETACH DELETE n")

        nodes = {
            "Requirement": data["requirements"],
            "Function": [{**f, "id": f["name"]} for f in data["functions"]],
            "Test": [{**t, "id": t["name"]} for t in data["tests"]],
        }
        for label, items in nodes.items():
            cols = NODE_COLUMNS[label]
            rows = [{c: item[c] for c in cols} for item in items]
            sets = ", ".join(f"n.{c} = row.{c}" for c in cols if c != "id")
            self.db.run(f"UNWIND $rows AS row MERGE (n:{label} {{id: row.id}}) SET {sets}", rows=rows)

        ids = {r["id"] for r in data["requirements"]}
        links = {
            "PARENT_OF": [(parent_id(i), i) for i in ids if parent_id(i) in ids],
            "IMPLEMENTED_BY": [(r["id"], f) for r in data["requirements"] for f in r["functions"]],
            "CALLS": [(f["name"], g) for f in data["functions"] for g in f["calls"]],
            "VERIFIED_BY": [(r, t["name"]) for t in data["tests"] for r in t["requirements"]],
        }
        for rel, pairs in links.items():
            a, b = RELATIONS[rel]
            rows = [{"a": x, "b": y} for x, y in sorted(pairs)]
            self.db.run(
                f"UNWIND $rows AS row MATCH (x:{a} {{id: row.a}}), (y:{b} {{id: row.b}}) "
                f"MERGE (x)-[:{rel}]->(y)",
                rows=rows,
            )

    # --- lookups used by the agents ---------------------------------------

    def requirement(self, rid: str) -> dict | None:
        rows = self.db.run(
            "MATCH (r:Requirement {id: $rid}) RETURN r.id AS id, r.app AS app, r.text AS text", rid=rid)
        return rows[0] if rows else None

    def parent(self, rid: str) -> list[dict]:
        return self.db.run(
            "MATCH (p:Requirement)-[:PARENT_OF]->(r:Requirement {id: $rid}) "
            "RETURN p.id AS id, p.text AS text", rid=rid)

    def descendants(self, rid: str) -> list[dict]:
        return self.db.run(
            "MATCH (r:Requirement {id: $rid})-[:PARENT_OF*1..3]->(c:Requirement) "
            "RETURN DISTINCT c.id AS id, c.text AS text ORDER BY id", rid=rid)

    def functions(self, rid: str) -> list[dict]:
        return self.db.run(
            "MATCH (r:Requirement {id: $rid})-[:IMPLEMENTED_BY]->(f:Function) "
            "RETURN f.id AS id, f.file AS file, f.line AS line, f.doc AS doc ORDER BY id", rid=rid)

    def callers(self, rid: str) -> list[dict]:
        """Functions that call the implementing code but are not themselves linked."""
        return self.db.run(
            "MATCH (r:Requirement {id: $rid})-[:IMPLEMENTED_BY]->(f:Function)<-[:CALLS]-(c:Function) "
            "WHERE NOT (r)-[:IMPLEMENTED_BY]->(c) "
            "RETURN DISTINCT c.id AS id, c.file AS file, c.line AS line ORDER BY id", rid=rid)

    def tests(self, rid: str) -> list[dict]:
        return self.db.run(
            "MATCH (r:Requirement {id: $rid})-[:VERIFIED_BY]->(t:Test) "
            "RETURN t.id AS id, t.file AS file, t.description AS description ORDER BY id", rid=rid)

    def sharing_code(self, rid: str, limit: int = 5) -> list[dict]:
        """Other requirements built on the same functions, most shared functions first."""
        return self.db.run(
            "MATCH (r:Requirement {id: $rid})-[:IMPLEMENTED_BY]->(f:Function)"
            "<-[:IMPLEMENTED_BY]-(o:Requirement) WHERE o.id <> $rid "
            "RETURN o.id AS id, o.text AS text, count(DISTINCT f) AS shared "
            f"ORDER BY shared DESC, id LIMIT {int(limit)}", rid=rid)

    def untested(self) -> list[dict]:
        return self.db.run(
            "MATCH (r:Requirement) WHERE NOT (r)-[:VERIFIED_BY]->(:Test) "
            "RETURN r.id AS id, r.text AS text ORDER BY id")

    def unimplemented(self) -> list[dict]:
        return self.db.run(
            "MATCH (r:Requirement) WHERE NOT (r)-[:IMPLEMENTED_BY]->(:Function) "
            "RETURN r.id AS id, r.text AS text ORDER BY id")
