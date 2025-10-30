import os, time, csv, requests
from typing import Dict, Iterable, List, Optional

NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
API_KEY = os.getenv("NVD_API_KEY", "")  # Use environment variable instead of hard-coding

def _nvd_get(cves: List[str]) -> dict:
    headers = {"apiKey": API_KEY} if API_KEY else {}
    # Be a good client
    headers["User-Agent"] = "ml-ids/1.0 (+https://local)"
    params = []
    for c in cves:
        params.append(("cveId", c))
    r = requests.get(NVD_API, headers=headers, params=params, timeout=30)
    if r.status_code == 429:
        time.sleep(6)
        r = requests.get(NVD_API, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def _extract_scores(item: dict) -> Dict[str, Optional[float]]:
    metrics = item.get("metrics", {})
    for key in ("cvssMetricV31", "cvssMetricV30"):
        arr = metrics.get(key) or []
        if arr:
            return {"cvss_v3": float(arr[0]["cvssData"]["baseScore"]), "cvss_v2": None}
    arr = metrics.get("cvssMetricV2") or []
    if arr:
        return {"cvss_v3": None, "cvss_v2": float(arr[0]["cvssData"]["baseScore"])}
    return {"cvss_v3": None, "cvss_v2": None}

def get_cvss_scores(cve_ids: Iterable[str]) -> Dict[str, Dict[str, Optional[float]]]:
    ids = [c.strip().upper() for c in cve_ids if c]
    out: Dict[str, Dict[str, Optional[float]]] = {}
    if not ids:
        return out
    CHUNK = 50
    for i in range(0, len(ids), CHUNK):
        data = _nvd_get(ids[i:i+CHUNK])
        for v in data.get("vulnerabilities", []):
            cve = v["cve"]["id"].upper()
            out[cve] = _extract_scores(v["cve"])
        time.sleep(0.6 if API_KEY else 1.2)
    for c in ids:
        out.setdefault(c, {"cvss_v3": None, "cvss_v2": None})
    return out

def build_cvss_mapping(attack_to_cves_csv: str, out_csv: str) -> None:
    # attack_to_cves.csv columns: Attack, CVEs (semicolon-separated)
    rows = []
    with open(attack_to_cves_csv, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            attacks = r["Attack"].strip()
            cves = [x.strip() for x in r["CVEs"].split(";") if x.strip()]
            rows.append((attacks, cves))
    all_cves = sorted({c for _, cves in rows for c in cves})
    scores = get_cvss_scores(all_cves)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Attack", "Average_CVSS"])
        for attack, cves in rows:
            vals = []
            for c in cves:
                d = scores.get(c, {})
                v = d.get("cvss_v3")
                if v is None:
                    v = d.get("cvss_v2")
                if v is not None:
                    vals.append(v)
            avg = round(sum(vals)/len(vals), 3) if vals else ""
            w.writerow([attack, avg])

if __name__ == "__main__":
    atk_map = os.getenv("ATTACK_TO_CVES", "data/attack_to_cves.csv")
    out = os.getenv("CVSS_CSV", "data/cvss_mapping.csv")
    if not os.path.exists(atk_map):
        print(f"Missing mapping file: {atk_map}")
    else:
        build_cvss_mapping(atk_map, out)
        print(f"Wrote {out}")