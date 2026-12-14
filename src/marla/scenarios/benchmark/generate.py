"""Write the four IJCAI benchmark scenario families (and matched permissive variants) as NASimEmu v2 YAML.

The committed files in src/marla/scenarios/benchmark/ are the source of truth; this script documents how they were
derived and regenerates them byte-for-byte (run from the repository root):

    .venv/bin/python src/marla/scenarios/benchmark/generate.py src/marla/scenarios/benchmark

(research/ijcai/scenario_benchmark/scripts/generate_scenarios.py is an identical study-local copy.)

Design rules (see report.md, "Scenario design"):
- One shared vocabulary for all families (2 OS, 7 exploitable services + the sensitive 3306_any_mysql, 4 processes,
  7 exploits, 4 privilege escalations) so a policy sees the same action types in every family.
- Every host draws >= 1 exploitable service and >= 1 OS-compatible process, and every process has a ROOT privilege
  escalation: every host is rootable once reached (no process-free privesc exists, so the process scan matters).
- Firewalls are explicit, directional and per service. A subnet whose incoming links are restricted always has a
  second incoming link from a subnet that is itself guaranteed reachable, and the permitted service sets of those
  links together cover every exploitable service. Every realization is therefore solvable (`marla scenario check`
  proves it), but WHICH route works depends on the services the hosts actually drew.
- Exploit and privilege-escalation success probabilities are 1.0 (deterministic outcomes, as in MARLA's other
  solvable scenarios); difficulty comes from structure, partial observability and firewalls.
"""

from __future__ import annotations

import sys
from pathlib import Path

WEB = ["80_linux_drupal", "80_linux_phpwiki", "80_windows_wp_ninja", "8080_any_tomcat"]
REMOTE = ["21_linux_proftpd", "445_windows_smb", "9200_windows_elasticsearch"]
DATA = ["3306_any_mysql"]
ALL = ["_all"]

SERVICES = ["21_linux_proftpd", "80_linux_drupal", "80_linux_phpwiki", "445_windows_smb", "80_windows_wp_ninja",
            "9200_windows_elasticsearch", "8080_any_tomcat", "3306_any_mysql"]
PROCESSES = ["p_linux_cron", "p_linux_sudo", "p_windows_spooler", "p_windows_schtasks"]
EXPLOITS = [  # name, service, os, access
    ("e_proftpd", "21_linux_proftpd", "linux", "user"),
    ("e_drupal", "80_linux_drupal", "linux", "user"),
    ("e_phpwiki", "80_linux_phpwiki", "linux", "user"),
    ("e_smb", "445_windows_smb", "windows", "user"),
    ("e_wp_ninja", "80_windows_wp_ninja", "windows", "user"),
    ("e_elasticsearch", "9200_windows_elasticsearch", "windows", "root"),
    ("e_tomcat", "8080_any_tomcat", None, "user"),
]
PRIVESCS = [  # name, process, os
    ("pe_cron", "p_linux_cron", "linux"),
    ("pe_sudo", "p_linux_sudo", "linux"),
    ("pe_spooler", "p_windows_spooler", "windows"),
    ("pe_schtasks", "p_windows_schtasks", "windows"),
]

# subnets: (label, size range, sensitive probability); index 0 (internet) is implicit.
# links: (a, b, permitted a->b, permitted b->a); every link is listed once.
FAMILIES = {
    "easy": {
        "title": "Easy: 2 subnets (DMZ -> internal target subnet), light firewall",
        "subnets": [("dmz", "2-4", 0.0), ("internal", "2-4", 0.3)],
        "links": [(0, 1, ALL, ALL), (1, 2, ALL, WEB)],
    },
    "medium": {
        "title": "Medium: 4 subnets, 2 target-bearing (service, db), moderate firewall",
        "subnets": [("dmz", "2-5", 0.0), ("user", "2-5", 0.0), ("service", "2-3", 0.6), ("db", "2-3", 0.6)],
        "links": [
            (0, 1, ALL, ALL),
            (1, 2, ALL, ["445_windows_smb"]),
            (1, 3, WEB, []),
            (2, 3, REMOTE, ["8080_any_tomcat"]),
            (2, 4, ["21_linux_proftpd", "445_windows_smb", "3306_any_mysql"], []),
            (3, 4, WEB + ["9200_windows_elasticsearch", "3306_any_mysql"], []),
        ],
    },
    "hard": {
        "title": "Hard: 6 subnets, 2 target-bearing (finance, vault) behind a management transit subnet, strong firewall",
        "subnets": [("dmz", "3-6", 0.0), ("user", "3-6", 0.0), ("dev", "3-6", 0.0), ("mgmt", "3-6", 0.0),
                    ("finance", "3-4", 0.4), ("vault", "3-4", 0.4)],
        "links": [
            (0, 1, ALL, ALL),
            (1, 2, ALL, ["445_windows_smb"]),
            (1, 3, WEB, []),
            (2, 3, REMOTE, ["8080_any_tomcat"]),
            (2, 4, REMOTE, []),
            (3, 4, WEB, []),
            (4, 5, ALL, ["21_linux_proftpd"]),
            (4, 6, WEB + DATA, []),
            (5, 6, REMOTE + DATA, []),
        ],
    },
    "very_hard": {
        "title": "Very Hard: 12 subnets, 10 non-target (two dead-end branches), 2 deep target-bearing subnets, "
                 "very strong firewall",
        "subnets": [("dmz", "3-8", 0.0), ("users_a", "3-8", 0.0), ("users_b", "3-8", 0.0), ("web", "3-8", 0.0),
                    ("printers", "3-8", 0.0), ("dev", "3-8", 0.0), ("apps", "3-8", 0.0), ("build", "3-8", 0.0),
                    ("mgmt", "3-8", 0.0), ("backup", "3-8", 0.0), ("finance", "3-4", 0.4), ("vault", "3-4", 0.4)],
        "links": [
            (0, 1, ALL, ALL),
            (1, 2, ALL, ["445_windows_smb"]),
            (1, 3, WEB, []),
            (1, 4, WEB, []),
            (2, 3, REMOTE, ["8080_any_tomcat"]),
            (2, 5, ALL, []),
            (3, 4, REMOTE, []),
            (3, 6, ALL, []),
            (3, 7, REMOTE, []),
            (4, 7, WEB, []),
            (6, 8, ALL, []),
            (6, 9, REMOTE, []),
            (7, 9, WEB, []),
            (9, 10, ALL, ["21_linux_proftpd"]),
            (9, 11, REMOTE + DATA, []),
            (10, 11, WEB + DATA, []),
            (10, 12, REMOTE + DATA, []),
            (11, 12, WEB + DATA, []),
        ],
    },
}
ADDRESS_SPACE_BOUNDS = "(13, 8)"  # shared: max 12 subnets + internet, max 8 hosts per subnet


def _list(items) -> str:
    return "[" + ", ".join(items) + "]"


def render(name: str, fam: dict, permissive: bool) -> str:
    subnets = fam["subnets"]
    n = len(subnets) + 1
    topo = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for a, b, _, _ in fam["links"]:
        topo[a][b] = topo[b][a] = 1
    out = [
        f"# MARLA IJCAI scenario benchmark -- {fam['title']}"
        + (" -- PERMISSIVE variant (every link permits every service; otherwise identical)" if permissive else ""),
        "# Generated by research/ijcai/scenario_benchmark/scripts/generate_scenarios.py; see "
        "src/marla/scenarios/benchmark/README.md.",
        "# NASimEmu v2 randomized format: subnet sizes, sensitive hosts, host OS/services/processes are drawn per "
        "episode; subnet IDs are permuted per episode.",
        f"subnets: [{', '.join(s for _, s, _ in subnets)}]",
        f"address_space_bounds: {ADDRESS_SPACE_BOUNDS}",
        "topology: [" + (",\n           ".join("[" + ", ".join(f"{c:d}" for c in row) + "]" for row in topo)) + "]",
        "subnet_labels:",
        *[f"  {i}: {label}" for i, (label, _, _) in enumerate(subnets, start=1)],
        "sensitive_hosts:  # per-host probability of being a sensitive target, per subnet",
        *[f"  {i}: {p}" for i, (_, _, p) in enumerate(subnets, start=1)],
        "os:", "  - linux", "  - windows",
        "services:", *[f"  - {s}" for s in SERVICES],
        "sensitive_services:", "  - 3306_any_mysql",
        "processes:", *[f"  - {p}" for p in PROCESSES],
        "exploits:",
    ]
    for e, svc, os_, acc in EXPLOITS:
        out += [f"  {e}:", f"    service: {svc}", f"    os: {os_ if os_ else 'none'}", "    prob: 1.0", "    cost: 1",
                f"    access: {acc}"]
    out.append("privilege_escalation:")
    for pe, proc, os_ in PRIVESCS:
        out += [f"  {pe}:", f"    process: {proc}", f"    os: {os_}", "    prob: 1.0", "    cost: 1", "    access: root"]
    out += ["service_scan_cost: 1", "os_scan_cost: 1", "subnet_scan_cost: 1", "process_scan_cost: 1",
            "host_configurations: _random"]
    if permissive:
        out.append("firewall: _subnets")
    else:
        out.append("firewall:  # (source subnet, destination subnet): services permitted in that direction")
        for a, b, ab, ba in fam["links"]:
            out.append(f"  '({a}, {b})': {_list(ab)}")
            out.append(f"  '({b}, {a})': {_list(ba)}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, fam in FAMILIES.items():
        (out_dir / f"{name}.v2.yaml").write_text(render(name, fam, permissive=False))
        (out_dir / "permissive").mkdir(exist_ok=True)
        (out_dir / "permissive" / f"{name}_permissive.v2.yaml").write_text(render(name, fam, permissive=True))
        print(f"wrote {name}.v2.yaml and permissive/{name}_permissive.v2.yaml")
