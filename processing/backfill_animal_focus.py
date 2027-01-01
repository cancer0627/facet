"""Backfill a single animal group without changing any culling decisions.

    python -m processing.backfill_animal_focus --group-id 123 [--apply]
"""

import argparse
from pathlib import Path

from db.connection import DEFAULT_DB_PATH, get_connection
from db.photo_groups import invalidate_groups
from models.animal_focus import measure_file


def members(conn, group_id):
    return [dict(row) for row in conn.execute(
        'SELECT path, category, tags, subject_bbox FROM photos WHERE group_id=? ORDER BY path',
        (group_id,))]


def signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def save_group(conn, group_id, results):
    """Commit only if all files and the complete membership still match."""
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        if {r['path'] for r in members(conn, group_id)} != set(results):
            raise ValueError('Group membership changed during focus detection')
        for path, (eye, head, size, mtime) in results.items():
            if signature(path) != (size, mtime):
                raise ValueError(f'File changed during focus detection: {path}')
            conn.execute('UPDATE photos SET animal_eye_sharpness=?, animal_head_sharpness=? '
                         'WHERE path=? AND group_id=?', (eye, head, path, group_id))
        invalidate_groups(conn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group-id', type=int, required=True)
    parser.add_argument('--db', default=DEFAULT_DB_PATH)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if not Path(args.db).is_file():
        parser.error('Database not found')
    with get_connection(args.db) as conn:
        photos = members(conn, args.group_id)
        if not photos:
            parser.error('Group not found')
        results = {}
        for photo in photos:
            path = photo['path']
            before = signature(path)
            eye, head = measure_file(photo)
            results[path] = (eye, head, *before)
            print(Path(path).name, 'eye', eye, 'head', head)
        if args.apply:
            save_group(conn, args.group_id, results)


if __name__ == '__main__':
    main()
