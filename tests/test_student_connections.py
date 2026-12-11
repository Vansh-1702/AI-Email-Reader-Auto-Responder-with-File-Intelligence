"""Assert handle closure explicitly, including on OSes that allow unlinking open DBs."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from placement.students import StudentStore, init_demo_database

ROOT = Path(__file__).resolve().parent.parent


class StudentConnectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / 'students.sqlite3'
        self.seed = ROOT / 'data/demo_students.json'
        self.connections = []
        self.real_connect = sqlite3.connect

        def tracked_connect(*args, **kwargs):
            conn = self.real_connect(*args, **kwargs)
            self.connections.append(conn)  # prevent garbage collection from hiding a leak
            return conn

        self.spy = patch('placement.students.sqlite3.connect', side_effect=tracked_connect)
        self.spy.start()
        self.addCleanup(self.spy.stop)
        # Close any leaked handles even if a pre-fix regression fails on Windows.
        self.addCleanup(self.close_remaining)

    def close_remaining(self):
        for connection in self.connections:
            connection.close()

    def assert_connections_closed(self):
        self.assertTrue(self.connections)
        for connection in self.connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('SELECT 1')

    def test_seed_commits_and_closes_connection(self):
        init_demo_database(self.db, self.seed)
        self.assert_connections_closed()
        with closing(self.real_connect(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM students').fetchone()[0], 5)

    def test_get_closes_connection_before_returning_profile(self):
        init_demo_database(self.db, self.seed)
        profile = StudentStore(self.db).get('S001')
        self.assertEqual(profile['cgpa'], 7.2)
        self.assert_connections_closed()

    def test_choices_closes_connection_before_returning_rows(self):
        init_demo_database(self.db, self.seed)
        self.assertEqual(len(StudentStore(self.db).choices()), 5)
        self.assert_connections_closed()

    def test_failed_seed_rolls_back_and_closes_connection(self):
        records = json.loads(self.seed.read_text())
        bad_seed = self.root / 'duplicates.json'
        bad_seed.write_text(json.dumps([records[0], records[0]]))
        with self.assertRaises(sqlite3.IntegrityError):
            init_demo_database(self.db, bad_seed)
        self.assert_connections_closed()
        with closing(self.real_connect(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM students').fetchone()[0], 0)

    def test_failed_get_closes_connection(self):
        with closing(self.real_connect(self.db)):
            pass  # a valid DB without the required table
        with self.assertRaises(sqlite3.OperationalError):
            StudentStore(self.db).get('S001')
        self.assert_connections_closed()

    def test_failed_choices_closes_connection(self):
        with closing(self.real_connect(self.db)):
            pass
        with self.assertRaises(sqlite3.OperationalError):
            StudentStore(self.db).choices()
        self.assert_connections_closed()


if __name__ == '__main__':
    unittest.main()
