# IJCAI scenario benchmark: Easy, Medium, Hard, Very Hard

Four randomized NASimEmu v2 scenario families with **certified, frozen seed pools** for the
MARLA IJCAI experiments (conditions A–D: baseline, baseline + LLM, assisted NO_QUERY, assisted + LLM).
They are referenced by path; `marla://` only resolves `scenarios/solvable/`.

| file | role |
|---|---|
| `easy.v2.yaml`, `medium.v2.yaml`, `hard.v2.yaml`, `very_hard.v2.yaml` | the four families |
| `permissive/<family>_permissive.v2.yaml` | the same family with `firewall: _subnets` (every service on every link), for future firewall ablations |
| `benchmark.yaml` | registry: horizon, acceptance rules, seed layout per family |
| `seeds/<family>_{train,validation,test}.csv` | certified seed lists (fingerprints truncated to 16 hex) |
| `generate.py` | writes the YAML files byte-for-byte (`python src/marla/scenarios/benchmark/generate.py src/marla/scenarios/benchmark`) |

## Families

| | Easy | Medium | Hard | Very Hard |
|---|---:|---:|---:|---:|
| subnets (excl. Internet) | 2 | 4 | 6 | 12 |
| target-bearing / non-target subnets | 1 / 1 | 2 / 2 | 2 / 4 | 2 / 10 |
| hosts per subnet (non-target / target-bearing) | 2–4 / 2–4 | 2–5 / 2–3 | 3–6 / 3–4 | 3–8 / 3–4 |
| hosts per realization (certified pool) | 4–8 | 8–16 | 18–32 | 46–82 (design 36–88) |
| sensitive targets (acceptance rule) | 1–2 | 2–4 | 2–4 | 2–4 |
| max depth (hops from Internet) | 2 | 3 | 4 | 6 |
| subnet links / restricted directed links | 1 / 1 of 2 | 5 / 9 of 10 | 8 / 14 of 16 | 17 / 29 of 34 |
| initially hidden subnets | 1 | 3 | 5 | 11 |
| episode horizon (provisional) | 40 | 80 | 150 | 300 |

Target-bearing subnets are smaller than the specification's per-subnet ranges (2–3 in Medium, 3–4 in Hard and
Very Hard) so that the per-host sensitivity probability yields 2–4 targets in most draws; the total-host maxima
are therefore 16 / 32 / 88 instead of 20 / 36 / 96.

All families share one vocabulary (OS linux/windows; services proftpd, drupal, phpwiki, smb, wp_ninja,
elasticsearch, tomcat, plus the sensitive mysql; processes cron, sudo, spooler, schtasks; 7 exploits, 4 ROOT
privilege escalations; every success probability 1.0), so a policy sees the same action types everywhere.
Per episode NASimEmu draws subnet sizes, sensitive hosts, each host's OS, services and processes, and permutes the
non-Internet subnet IDs. The topology and the firewall are fixed per family (NASimEmu cannot randomize them);
because subnet IDs are permuted, the firewall *as observed in subnet IDs* changes between episodes.

## Firewalls

Firewalls are explicit, directional and per service (NASimEmu `firewall: {"(a, b)": [services]}`; NASim checks
them for every exploit from a compromised source subnet into a different subnet). Services are grouped into WEB
(drupal, phpwiki, wp_ninja, tomcat), REMOTE (proftpd, smb, elasticsearch) and DATA (mysql). A subnet whose
incoming links are restricted always has a second incoming link from a subnet that is itself reachable, and the
permitted sets of those links together cover every exploitable service: every realization is solvable, but
**which** route works depends on the services its hosts drew. Most reverse directions are closed (`[]`).
Easy has a single route, so only its reverse link is restricted (light firewall).

## Acceptance rules and certification

`marla.scenario.benchmark.Certifier.certify(seed)` realizes the seed through MARLA's own reset pipeline
(`NasimEmuAdapter.reset`, including MARLA's deterministic zero-target regeneration) and accepts it only if

1. the target count is in the family's range and every target-bearing subnet holds a target;
2. MARLA's static solvability checker proves the **realized** network (firewall, services, OS, processes)
   solvable;
3. a completion witness built from ground truth (firewall-aware pivot tree; service scan, exploit,
   process scan, privilege escalation, subnet scan) fits in the horizon including FINISH, and **replaying**
   it through a fresh `NasimEmuAdapter` reaches the objective and a successful FINISH.

Rejected seeds are never repaired; the next consecutive seed is tried. Pools exclude realizations whose canonical
fingerprint (subnets keyed by YAML index, hosts as an unordered multiset per subnet) already appears in an earlier
split or stream. Actions are deterministic, so the witness proves the mission is completable within the horizon;
it does not say how likely a learning agent is to find it.

## Seeds

| family | train streams (5, 10 M apart) | validation | test |
|---|---|---|---|
| easy | 100 000 000 + k·10 M | 2 000 000 000 | 3 000 000 000 |
| medium | 150 000 000 + k·10 M | 2 010 000 000 | 3 010 000 000 |
| hard | 200 000 000 + k·10 M | 2 020 000 000 | 3 020 000 000 |
| very_hard | 250 000 000 + k·10 M | 2 030 000 000 | 3 030 000 000 |

Each seed list holds the consecutive accepted seeds from its base (train: 200 per stream, 1 000 in total;
validation 100; test 200). The validation and test lists are frozen. MARLA's periodic evaluation seeds
(`1e9 + i`) are disjoint from every range. **MARLA training and evaluation do not read seed lists yet**: until
they do, a run started from these YAML files samples the unfiltered family distribution.

```bash
marla scenario certify src/marla/scenarios/benchmark/benchmark.yaml very_hard --seeds 3030000000-3030000009 --witness
marla scenario benchmark-seeds src/marla/scenarios/benchmark/benchmark.yaml hard --verify [--recertify]
marla scenario benchmark-seeds src/marla/scenarios/benchmark/benchmark.yaml hard --extend-train 0 --count 500
marla scenario plot src/marla/scenarios/benchmark/very_hard.v2.yaml --seed 260000048 -o plots/
```

`--extend-train K` appends certified realizations to stream K after its last seed, excluding every canonical
fingerprint already in the family's lists; validation and test lists are never touched.
