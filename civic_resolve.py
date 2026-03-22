"""Civic authority tool — list issues and resolve them manually.

Usage:
    python civic_resolve.py list                    # List all issues
    python civic_resolve.py resolve <issue_id>      # Resolve an issue
    python civic_resolve.py assign <issue_id> <org>  # Assign to org
"""

from __future__ import annotations

import logging
import sys

from spanner_store import (
    assign_issue_to_org,
    get_database,
    resolve_issue_manually,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def list_issues():
    db = get_database()
    with db.snapshot() as snap:
        rows = list(snap.execute_sql(
            "SELECT IssueId, CategoryId, Status, Severity, Latitude, Longitude "
            "FROM Issues ORDER BY CreatedAt DESC"
        ))
    if not rows:
        print("No issues found.")
        return
    print(f"\n{'ID':<38} {'Category':<22} {'Status':<12} {'Severity':<10} {'GPS'}")
    print("-" * 110)
    for r in rows:
        print(f"{r[0]:<38} {r[1]:<22} {r[2]:<12} {r[3] or '-':<10} ({r[4]:.4f}, {r[5]:.4f})")
    print()


def resolve_issue(issue_id: str):
    actor = "user-dev-adit"  # Civic authority user
    resolve_issue_manually(issue_id, actor, "Pothole repaired by road crew")
    print(f"Issue {issue_id} marked RESOLVED by {actor}")


def assign_issue(issue_id: str, org_id: str):
    actor = "user-dev-adit"
    assign_issue_to_org(issue_id, org_id, actor)
    print(f"Issue {issue_id} assigned to {org_id}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "list":
        list_issues()
    elif cmd == "resolve" and len(sys.argv) >= 3:
        resolve_issue(sys.argv[2])
    elif cmd == "assign" and len(sys.argv) >= 4:
        assign_issue(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
