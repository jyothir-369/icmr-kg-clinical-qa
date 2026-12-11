"""Shared Neo4j driver (one process-wide driver, created lazily).

Callers must not spin up a fresh driver per query: Neo4jClient is now a
thin facade over a single cached driver. close() on a shared facade does
NOT close the driver (that would break other holders); the driver is
closed by close_shared_driver() at explicit process shutdown (API
lifespan exit). One-shot CLIs (loader/validate) simply exit.

execute_read/execute_write fail LOUDLY on connectivity errors (no silent
empty results): retrieval callers decide whether to degrade (e.g. parsed-
chunk fallback) or propagate. Silent [] on failure hid outages before.
"""

import threading

from neo4j import READ_ACCESS, WRITE_ACCESS, GraphDatabase

from src.config import settings

_LOCK = threading.Lock()
_DRIVER = None


def _get_driver(timeout: float = 3.0):
    global _DRIVER
    if _DRIVER is None:
        with _LOCK:
            if _DRIVER is None:
                if not settings.neo4j_password:
                    raise ValueError("NEO4J_PASSWORD environment variable is required to connect to Neo4j.")
                _DRIVER = GraphDatabase.driver(
                    settings.neo4j_uri,
                    auth=(settings.neo4j_user, settings.neo4j_password),
                    connection_timeout=timeout,
                )
    return _DRIVER


def close_shared_driver():
    global _DRIVER
    with _LOCK:
        if _DRIVER is not None:
            try:
                _DRIVER.close()
            finally:
                _DRIVER = None


def get_client(timeout: float = 3.0):
    """Shared-driver client for long-lived processes (API/UI). Do not close."""
    return Neo4jClient(timeout=timeout, owned=False)


class Neo4jClient:
    def __init__(self, uri=None, user=None, password=None, timeout=3.0, owned=True):
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.timeout = timeout
        self.owned = owned
        self._explicit = uri is not None or user is not None or password is not None
        self.driver = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def connect(self):
        if self.driver is not None and getattr(self, "_verified", False):
            return
        if self._explicit:
            if not self.password:
                raise ValueError("NEO4J_PASSWORD environment variable is required to connect to Neo4j.")
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self.password), connection_timeout=self.timeout
            )
        else:
            self.driver = _get_driver(timeout=self.timeout)

    def close(self):
        # Shared driver lives for the process; closing a facade must NOT kill
        # it (other holders — e.g. gate_f4's client while loader runs — would
        # break). Only an explicit-driver client closes its own driver, and
        # long-lived processes call close_shared_driver() at shutdown.
        if self.driver is None:
            return
        if self.owned and self._explicit:
            self.driver.close()
        self.driver = None

    def verify(self):
        # One connectivity check per client instance; repeated calls are no-ops.
        if getattr(self, "_verified", False):
            return
        self.connect()
        self.driver.verify_connectivity()
        self._verified = True

    def run_in_transaction(self, fn):
        """Run fn(tx) in a single transaction; caller may raise to rollback via tx.rollback()."""
        self.connect()
        with self.driver.session(default_access_mode=WRITE_ACCESS) as session:
            with session.begin_transaction() as tx:
                result = fn(tx)
                return result

    def _run(self, query, parameters, write):
        from neo4j.exceptions import ServiceUnavailable, SessionExpired

        from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

        @retry(
            retry=retry_if_exception_type((ServiceUnavailable, SessionExpired)),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
            reraise=True,
        )
        def _once():
            mode = WRITE_ACCESS if write else READ_ACCESS
            with self.driver.session(default_access_mode=mode) as session:
                fn = session.execute_write if write else session.execute_read
                return [rec.data() for rec in fn(lambda tx: list(tx.run(query, parameters or {})))]

        return _once()

    def execute_read(self, query: str, parameters=None):
        self.connect()
        return self._run(query, parameters, write=False)

    def execute_write(self, query: str, parameters=None):
        self.connect()
        return self._run(query, parameters, write=True)

    def batch(self, query: str, rows: list, size: int = 500):
        self.connect()
        for i in range(0, len(rows), size):
            chunk = rows[i : i + size]
            self.execute_write(query, {"batch": chunk})


__all__ = ["Neo4jClient", "get_client", "close_shared_driver"]
